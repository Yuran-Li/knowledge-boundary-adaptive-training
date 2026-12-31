"""One durable claim per generation, refill free slots on the first ready engine."""

from pathlib import Path
from multiprocessing.connection import wait
import time, os
from ..common import check, sha, read, digest, write, local
from ..evaluation.protocol import generation
from ..handoff import WEIGHT
from ..devices import reserve
from .workers import Child, shutdown
from . import telemetry as tm


def probe_student(folder, cards, doc, equipment):
    """Use the existing evaluation engine check without the eight-card training exercise."""
    from ..baseline.monitor import Monitor
    from ..baseline.preflight import engine
    from ..common import commit as source_commit

    folder.mkdir(parents=True, exist_ok=True)
    path, weight = Path(doc["adapter_path"]), doc["files"][WEIGHT]
    children = []
    with Monitor("preflight", folder, cards) as monitor:
        try:
            for d in cards:
                children.append(Child(d, engine, d, path, weight, False))
            for child in children:
                check(child.receive()["finite"], "external engine")
        finally:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
            shutdown(children, stop="release")
    for d, gpu in zip(cards, equipment, strict=True):
        info = monitor.data[d]
        check(
            info["uuid"] == gpu[0] and info["min_free"] >= 4 * 1024**3,
            "GPU or memory drift",
        )
    check(
        source_commit() == doc["identity"]["source"]
        and all(sha(local(path, k)) == h for k, h in doc["files"].items()),
        "evaluation source or Student changed",
    )


class Queue:
    def __init__(self, jobs, width):
        check(
            1 <= width <= 8 and len({k for k, x in jobs}) == len(jobs),
            "duplicate evaluation or width",
        )
        self.todo = iter(jobs)
        self.live = [{} for i in range(width)]
        self.done = set()

    def fill(self, i):
        pending = self.live[i]
        new = []
        while len(pending) < 32:
            item = next(self.todo, None)
            if item is None:
                break
            k, x = item
            pending[k] = x
            new.append(item)
        return new

    def finish(self, i, k):
        check(k in self.live[i] and k not in self.done, "wrong evaluation rank or key")
        self.done.add(k)
        return self.live[i].pop(k)


def worker(pipe, model, out, owner):
    from ..engine import create

    cfg = model["engine"]
    llm, Params, Request = tm.call(
        "vllm_init", create, model["base_path"], cfg["engine"]["maxlen"]
    )
    from vllm.sampling_params import RequestOutputKind

    adapter = Request(model["weight_id"], 1, model["adapter_path"])
    eng = llm.llm_engine
    pipe.send(("ready", os.getpid()))
    pending = {}
    while (new := pipe.recv()) is not None:
        for key, x in new:
            check(
                key == generation(model, x) and key not in pending, "request identity"
            )
            p = Params(**cfg["decoding"], max_tokens=x["cap"], seed=x["seed"])
            p.output_kind = RequestOutputKind.FINAL_ONLY
            eng.add_request(
                key,
                dict(prompt_token_ids=x["prompt_token_ids"]),
                p,
                lora_request=adapter,
            )
            pending[key] = x
        result = []
        check(pending, "empty dispatch")
        while not result:
            for response in eng.step():
                k = response.request_id
                x = pending.pop(k)
                check(
                    response.finished
                    and len(response.outputs) == 1
                    and list(response.prompt_token_ids) == x["prompt_token_ids"]
                    and set(eng.list_loras()) == {1},
                    "evaluation response",
                )
                y = response.outputs[0]
                value = dict(
                    token_ids=list(y.token_ids),
                    text=y.text,
                    finish_reason=y.finish_reason,
                    stop_reason=y.stop_reason,
                )
                packet = dict(key=k, request=digest(x), owner=owner, value=value)
                write(
                    out / (k + ".json"), dict(packet=packet, sha=digest(packet)), True
                )
                result.append(k)
        pipe.send(result)
    check(not pending and not eng.has_unfinished_requests(), "undrained engine")


def commit(cache, out, k, x, owner):
    r = read(local(out, k + ".json"))
    pkt = r["packet"]
    check(
        r["sha"] == digest(pkt)
        and (pkt["key"], pkt["request"], pkt["owner"]) == (k, digest(x), owner),
        "result identity",
    )
    cache.finish(k, owner, pkt["value"], x["cap"])


def recover(cache, jobs):
    # Unknown in-flight work remains blocked. Only an intact staged answer can be finalized.
    recovered = 0
    for k, x in jobs:
        record = cache.live.get(k)
        if record and record[0] == "inflight":
            owner = record[1]
            check(owner.startswith("unified-") and owner[8:].isdigit(), "foreign claim")
            commit(cache, local(cache.path.parent, owner), k, x, owner)
            recovered += 1
    return recovered


def dispatch(cache, doc, jobs, width, admit):
    q = Queue(jobs, width)
    owner = "unified-" + str(time.time_ns())
    out = cache.path.parent / owner
    out.mkdir(parents=True)
    write(
        out / "run.json",
        dict(
            width=width,
            owner=owner,
            model=digest(doc),
            jobs=digest([k for k, x in jobs]),
        ),
        True,
    )
    check(all(x["cap"] == 8192 for _, x in jobs), "missing historical 16K source")
    admit()
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
        os.environ["CUDA_VISIBLE_DEVICES"].split(",")[:width]
    )
    if width == 1:
        # Keep the original single-engine scheduler. live.dispatch sees the
        # completed generations and only fills missing scores.
        from ..evaluation.runner import generate

        return generate(cache, doc, [(k, doc["engine"], x) for k, x in jobs], owner)
    children = []
    with reserve(width) as cards:
        try:
            for d in cards:
                children.append(Child(d, worker, doc, out, owner))
            active = {}

            def feed(i):
                new = q.fill(i)
                if new:
                    cache.register([k for k, _ in new], owner)
                c = children[i]
                if q.live[i]:
                    active[c.pipe] = i
                    c.pipe.send(new)

            for i, c in enumerate(children):
                c.ready()
                feed(i)
            while active:
                ready = wait(list(active), timeout=3600)
                check(ready, "evaluation timeout")
                for pipe in ready:
                    i = active.pop(pipe)
                    keys = pipe.recv()
                    check(bool(keys), "empty completion")
                    for k in keys:
                        commit(cache, out, k, q.finish(i, k), owner)
                    feed(i)
            check(q.done == {k for k, x in jobs}, "missing evaluation result")
            for name, h in doc["files"].items():
                check(
                    sha(Path(doc["adapter_path"]) / name) == h, "loaded weights changed"
                )
        finally:
            shutdown(children)
