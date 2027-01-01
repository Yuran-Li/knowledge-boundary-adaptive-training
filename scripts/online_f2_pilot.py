"""Frozen 16-question pilot. Offline preparation by default, opt in for dispatch."""

import argparse
import fcntl
import getpass
import json
import os
import runpy
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kbat.common import check, digest, js, lines, read, sha, write
from src.kbat.online_f2.judge import packet

LIMIT = 10**9
MODEL = "gpt-6-luna"


def client(old):
    v = Path((old / "private/export").read_text().strip())
    for k, h in [
        (
            "luna_first.py",
            "841254c4bc5e844d3ff61c6a1aa52eed06deaee23a93c7f8166b642aac03e17f",
        ),
        ("luna.py", "30dc957786239879c3ba65dcfd2cd037b38457d816b0d163a2be22346571f670"),
        (
            "scripts/check_returns.py",
            "fd4b21c983ea8d3a0d629491d4cea8c1fb00510e99b19faa4f02de2075321042",
        ),
    ]:
        check(sha(v / k) == h, "client pin")
    rates = old / "scripts/rates.py"
    check(
        sha(rates)
        == "647388697225af156540ef1cce6d9800e4226b7598492dd5c1ebaa839866c97c",
        "price basis",
    )
    api = runpy.run_path(str(v / "luna_first.py"))
    dest, model, name = api["settings"]()
    check(
        dest == ("api.openai.com", 443, "/v1/chat/completions", "chat")
        and model == MODEL,
        "endpoint or model drift",
    )
    return api, dest, name, runpy.run_path(str(rates))["charge"]


def make(api, prior, rq2):
    frozen = read(prior / "VALIDATION.json")
    p = prior / "pilot"
    check(
        sha(p / "private-index.json") == frozen["files"]["pilot/private-index.json"],
        "index",
    )
    check(
        sha(rq2 / "panel.jsonl") == frozen["inputs"][str(rq2 / "panel.jsonl")], "panel"
    )
    roster = read(p / "private-index.json")
    byq = defaultdict(list)
    jobs = {}
    source = {v["qid"]: v for v in lines(rq2 / "panel.jsonl")}

    def add(mode, data, items):
        prompt = data["instructions"] + " Only output JSON."
        if mode == "group":
            prompt += ' Evaluate every student independently. Never transfer evidence between students. Return {"answers":{"s0":{"labels":{...}},...}} for all eight student keys.'
        req = json.loads(api["payload"]("chat", MODEL, js(data)))
        req.update(
            max_completion_tokens=2048 if mode == "single" else 8192,
            store=False,
            service_tier="default",
        )
        req["messages"].insert(0, dict(role="developer", content=prompt))
        body = js(req).encode()
        id_ = digest([mode, digest(body), [r["request"] for r in items]])
        n = len(body) + 1024
        cap = req["max_completion_tokens"]
        check(
            n + cap <= 1050000
            and not req["store"]
            and not req["stream"]
            and id_ not in jobs,
            "scope",
        )
        reserved = n * (100 if n <= 272000 else 200) + cap * (
            500 if n <= 272000 else 750
        )
        jobs[id_] = dict(
            mode=mode,
            uid=id_,
            input_hash=digest(body),
            items=items,
            reserved=reserved,
            body=body,
            nodes=[x["id"] for x in data["targets"]],
        )

    n = 0
    for row in roster:
        q = row["qid"]
        r = source[q]
        f = row["request"] + ".json"
        data = read(p / "requests" / f)
        b = read(p / "cache" / f)["binding"]
        a = r["attempts"][row["slot"]]
        targets = [
            {k: x[k] for k in ["id", "claim", "parents", "criterion", "equivalence"]}
            for x in r["dag"]["nodes"]
        ]
        check(
            b["key"] == "pilot-" + a["key"]
            and b["slot"] == row["slot"]
            and digest(b) == row["request"]
            and digest(data) == row["input"]
            and data == packet(r["question"], targets, a["text"]),
            "unblinded or altered input",
        )
        check(
            not any(
                (p / k / f).exists() for k in ["attempts", "receipts", "responses"]
            ),
            "check legacy paid receipts before sending",
        )
        add("single", data, [row])
        byq[q].append((row, data))
        n += len(targets)
    for q, group in byq.items():
        check([w[0]["slot"] for w in group] == list(range(8)), "slots")
        ordered = sorted(group, key=lambda v: digest(["pack-v1", v[0]["request"]]))
        data = {k: v for k, v in group[0][1].items() if k != "student"}
        data["students"] = {
            "s" + str(i): v[1]["student"] for i, v in enumerate(ordered)
        }
        add("group", data, [v[0] for v in ordered])
    check(len(jobs) == 144 and len(byq) == 16 and n == 568, "pilot")
    return jobs


def parse(result, j):
    check(result["model"] == MODEL and len(result["choices"]) == 1, "model/count")
    ch = result["choices"][0]
    msg = ch["message"]
    check(
        ch["finish_reason"] == "stop"
        and not msg.get("refusal")
        and not msg.get("tool_calls"),
        "refusal or truncation",
    )

    def unique(a):
        check(len(a) == len(dict(a)), "duplicate")
        return dict(a)

    data = json.loads(msg["content"], object_pairs_hook=unique)
    items = j["items"]
    if j["mode"] == "single":
        ans = [data]
    else:
        check(set(data["answers"]) == {"s" + str(i) for i in range(8)}, "batch")
        ans = [data["answers"]["s" + str(i)] for i in range(8)]
    labels = {}
    for row, res in zip(items, ans, strict=True):
        # The frozen single-trajectory prompt explicitly permits a target-keyed object.
        # Only unwrap an exact one-key envelope. Do not coerce, fill or drop answers.
        check(isinstance(res, dict), "object")
        lab = res["labels"] if set(res) == {"labels"} else res
        check(
            isinstance(lab, dict) and all(isinstance(x, str) for x in lab.values()),
            "label mapping",
        )
        check(
            set(lab) == set(j["nodes"])
            and set(lab.values()) <= {"YES", "PARTIAL", "NO", "UNKNOWN"},
            "labels",
        )
        labels[row["request"]] = lab
    return labels


def run(root, old, prior, rq2, send):
    api, dest, name, charge = client(old)
    jobs = make(api, prior, rq2)
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    lock = (root / "dispatch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    f = root / "manifest.json"
    manifest = {k: {a: b for a, b in j.items() if a != "body"} for k, j in jobs.items()}
    if f.exists():
        check(read(f) == manifest, "frozen requests")
    else:
        write(f, manifest, exclusive=True)

    def path(folder, j):
        return root / folder / (j["uid"] + ".json")

    def settle(j):
        p = path("receipt", j)
        result = read(p)
        check(result["input_hash"] == j["input_hash"], "response identity")
        reply = result.get("reply", {})
        fee = charge(reply)
        cost = j["reserved"]
        if fee.get("estimated_usd") is not None:
            cost = int(Decimal(fee["estimated_usd"]) * LIMIT)
        check(0 <= cost <= j["reserved"], "usage exceeds reservation")
        try:
            labels = parse(reply, j)
            status = "OK"
        except (ValueError, LookupError, TypeError, AttributeError):
            labels = {}
            status = "INVALID" if reply else "UNSETTLED"
        record = dict(
            status=status,
            seconds=result["seconds"],
            model=reply.get("model"),
            cost=cost,
            fee=fee,
            labels=labels,
            receipt=sha(p),
            mode=j["mode"],
        )
        write(path("settled", j), record)
        return record

    paid = {}
    pending = []
    for k, j in jobs.items():
        if path("receipt", j).exists():
            paid[k] = settle(j)
        elif path("attempt", j).exists():
            paid[k] = dict(cost=j["reserved"], status="UNSETTLED")
        else:
            pending.append(j)

    def retries():
        # Only definitive incomplete responses or the pinned client's non-success exception.
        # Retain the first attempt and its entire cost/reserve. Never replay a missing receipt.
        extra = {}
        for k, j in jobs.items():
            if not path("receipt", j).exists() or paid[k]["status"] == "OK":
                continue
            result = read(path("receipt", j))
            r = result.get("reply", {})
            truncated = r.get("model") == MODEL and any(
                c.get("finish_reason") == "length" for c in r.get("choices", [])
            )
            if not truncated and result.get("error") != "Stop":
                continue
            req = json.loads(j["body"])
            if truncated:
                req["max_completion_tokens"] *= 2
            body = js(req).encode()
            uid = digest(["retry-once-v1", k, digest(body)])
            n = len(body) + 1024
            cap = req["max_completion_tokens"]
            check(n + cap <= 1050000, "retry context")
            reserved = n * (100 if n <= 272000 else 200) + cap * (
                500 if n <= 272000 else 750
            )
            item = dict(
                j,
                uid=uid,
                parent=k,
                body=body,
                reserved=reserved,
                input_hash=digest(body),
            )
            extra[uid] = {a: b for a, b in item.items() if a != "body"}
            if path("receipt", item).exists():
                paid[uid] = settle(item)
            elif path("attempt", item).exists():
                paid[uid] = dict(cost=reserved, status="UNSETTLED")
            else:
                pending.append(item)
        if extra:
            if (root / "repairs.json").exists():
                check(
                    all(
                        extra.get(k) == v
                        for k, v in read(root / "repairs.json").items()
                    ),
                    "retry drift",
                )
            write(root / "repairs.json", extra)

    retries()

    def status():
        s = dict(
            states=dict(Counter(r["status"] for r in paid.values())),
            usd_including_unknown=sum(r["cost"] for r in paid.values()) / LIMIT,
            pending=len(pending),
        )
        write(root / "status.json", s)
        print(s, flush=True)

    status()
    if not send or not pending:
        return
    if not name and not sys.stdin.isatty():
        raise SystemExit("Private terminal required. No requests sent.")
    key = os.environ[name] if name else getpass.getpass("Luna API key (hidden): ")
    check(len(key) > 15 and all(33 <= ord(c) <= 126 for c in key), "credential")

    def post(j):
        start = time.time()
        try:
            data = dict(reply=api["post"](dest, key, j["body"]))
        except Exception as e:
            data = dict(error=type(e).__name__)
            if isinstance(e, api["Stop"]):
                import re

                code = re.search(r"HTTP (\d{3})", str(e))
                if code:
                    data["http"] = int(code[1])
        write(
            path("receipt", j),
            dict(
                start=start,
                seconds=time.time() - start,
                input_hash=j["input_hash"],
                **data,
            ),
            exclusive=True,
        )
        return settle(j)

    # Single writer. The attempt file reserves the full bound even after a crash.
    with ThreadPoolExecutor(max_workers=8) as pool:
        active = {}
        stop = False
        # Dispatch at most one repair per failed logical request, including new truncations.
        while pending or active:
            while not stop and pending and len(active) < 8:
                j = pending[0]
                if active and (
                    len(paid) == 0 or next(iter(active.values()))["mode"] != j["mode"]
                ):
                    break
                if (
                    sum(v["cost"] for v in paid.values())
                    + sum(v["reserved"] for v in active.values())
                    + j["reserved"]
                    > LIMIT
                ):
                    break
                pending.pop(0)
                write(
                    path("attempt", j),
                    dict(
                        input_hash=j["input_hash"],
                        reserved=j["reserved"],
                        time=time.time(),
                    ),
                    exclusive=True,
                )
                active[pool.submit(post, j)] = j
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in done:
                j = active.pop(f)
                r = f.result()
                paid[j["uid"]] = r
                if (
                    r["status"] == "UNSETTLED"
                    or r["model"] != MODEL
                    or not r["fee"].get("estimated_usd")
                ):
                    stop = True
            if not active and not pending and not stop:
                retries()
            if len(paid) % 8 == 0 or stop:
                status()
    status()


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for key in ("out", "client", "prior", "rq2"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--send", action="store_true")
    a = p.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    run(a.out, a.client, a.prior, a.rq2, a.send)
