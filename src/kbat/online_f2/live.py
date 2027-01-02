"""Batch exchange over private Unix sockets carried by the deployment SSH connection."""

import json
import os
import socket
import stat
import time
from pathlib import Path

from ..common import check, digest, js, read, write
from .judge import INSTRUCTIONS, Judge, Pending

VERSION = "gpt-6-luna"
PROTOCOL = "rq2-single-live-e1-v1"
LIMIT = 16 * 1024 * 1024


def judge_id():
    return [VERSION, PROTOCOL, digest(INSTRUCTIONS.encode())]


def persist(path, data):
    if not path.exists():
        write(path, data, exclusive=True)
    check(read(path) == data, "immutable batch changed")


def send(stream, obj):
    data = js(obj).encode()
    check(0 < len(data) <= LIMIT, "message size")
    stream.sendall(len(data).to_bytes(4, "big") + data)


def receive(stream):
    def take(n):
        data = bytearray()
        while len(data) < n:
            chunk = stream.recv(min(65536, n - len(data)))
            if not chunk:
                raise EOFError()
            data.extend(chunk)
        return data

    n = int.from_bytes(take(4), "big")
    check(0 < n <= LIMIT, "message size")
    return json.loads(take(n))


def exchange(path, req, timeout):
    path = Path(path)
    check(
        path.is_absolute()
        and path.resolve() == path
        and path.is_socket()
        and path.stat().st_uid == os.getuid()
        and stat.S_IMODE(path.parent.stat().st_mode) & 0o077 == 0,
        "private SSH socket required",
    )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(timeout)
        stream.connect(str(path))
        send(stream, req)
        reply = receive(stream)
    check(reply["request"] == digest(req), "foreign response")
    return reply


def identity(graph, tokens, step, slot, key):
    return digest(
        dict(
            graph=graph.signature,
            qid=graph.qid,
            answer=digest(tokens),
            judge=judge_id(),
            epoch=1,
            step=step,
            slot=slot,
            key=key,
        )
    )


class Live:
    """One request per real Zero trajectory. Ship the batch together, bound to its policy."""

    def __init__(self, root, run, seal, args):
        self.args = args
        self.judge = Judge(*judge_id(), None)
        self.root, self.run, self.seal = root, run, seal
        self.labels = {}

    def prepare(self, batch, route, keys, answers, bank):
        step = batch["step"]
        bound = read(self.args.store / f"bound-{step:03}.json")
        score = read(self.args.store / f"score-{step:03}.json")
        graded = read(self.args.store / f"graded-{step:03}.json")
        check(
            bound["keys"] == keys == score["keys"]
            and score["version"] == bound["version"]
            and score["batch"] == batch
            and graded["request"] == digest(score),
            "behavior or score identity",
        )
        route.verify(graded)
        tags = graded["rewards"]
        version = bound["version"]
        self.labels = {}
        step = batch["step"]
        rows = []
        for i, plan in enumerate(route.plans):
            if plan.action != "OPSD":
                continue
            g = bank[batch["ids"][i]]
            for j in range(i * 8, i * 8 + 8):
                check(str(tags[j]) == "0", "not a Zero trajectory")
                uid = identity(g, answers[j], step, j % 8, keys[j])
                rows.append(
                    dict(j=j, key=keys[j], qid=g.qid, tokens=answers[j], uid=uid)
                )
        if not rows:
            return None
        req = dict(
            run=self.run,
            bank=self.seal,
            judge=judge_id(),
            version=version,
            step=step,
            tags=list(map(str, tags)),
            rows=rows,
        )
        path = self.root / self.run / f"step-{step:03d}"
        persist(path / "request.json", req)
        dest = path / "receipt.json"
        start = time.monotonic()
        hit = dest.exists()
        if hit:
            reply = read(dest)
        else:
            for attempt in range(3):
                try:
                    reply = exchange(self.root / "judge.sock", req, 240)
                except (OSError, EOFError, ValueError):
                    if attempt == 2:
                        raise Pending("Judge transport unavailable") from None
                    time.sleep(2**attempt)
                    continue
                if reply.get("status") != "OK":
                    raise Pending("Lab Judge pending, inspect Lab status")
                break
        check(
            reply["request"] == digest(req)
            and reply["status"] == "OK"
            and reply["checksum"] == digest(reply["labels"])
            and len(reply["labels"]) == len(rows)
            and set(reply["labels"]) == {r["uid"] for r in rows},
            "Judge coverage",
        )
        for row in rows:
            bank[row["qid"]].reveal(reply["labels"][row["uid"]])
        persist(dest, reply)
        self.labels = reply["labels"]
        timing = dict(
            step=step,
            request=digest(req),
            seconds=time.monotonic() - start,
            cache_hit=hit,
            result=digest(self.labels),
            slots=len(rows),
        )
        write(path / f"wait-{time.time_ns()}.json", timing, exclusive=True)
        return timing

    def ask(self, g, tokens, *, epoch, step, slot, key):
        check(epoch == 1, "live single pass")
        uid = identity(g, tokens, step, slot, key)
        check(uid in self.labels, "missing Judge result")
        return self.labels[uid], uid
