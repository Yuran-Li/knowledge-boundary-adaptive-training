"""One durable claim per generation, refill free slots on the first ready engine."""

from pathlib import Path
from multiprocessing.connection import wait
import time, os
from ..common import check, sha, read, digest, write, local, commit as source_commit
from ..handoff import WEIGHT
from ..evaluation.protocol import generation
from ..devices import reserve
from .workers import Child, shutdown
from . import telemetry as tm


def select_devices(width):
    """Keep the original scheduler's ordered prefix, including during admission."""
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    check(
        1 <= width <= len(ids) <= 8
        and len(set(ids)) == len(ids)
        and all(i.isascii() and i.isdigit() and str(int(i)) == i for i in ids),
        "assign 1-8 distinct GPU indices and set --eval-gpus within that assignment",
    )
    return ",".join(ids[:width])


def probe_student(folder, cards, doc):
    """Run the frozen external engine probe on the assigned Student replicas only."""
    from ..baseline.monitor import Monitor
    from ..baseline.preflight import engine
    from ..devices import envgpu

    folder.mkdir(parents=True, exist_ok=True)
    path, weight = Path(doc["adapter_path"]), doc["files"][WEIGHT]
    saved = {k: os.environ.get(k) for k in envgpu(cards[0])}
    children = []
    with Monitor("preflight", folder, cards) as monitor:
        try:
            for card in cards:
                children.append(Child(card, engine, card, path, weight, False))
            engines = {d: c.receive() for d, c in zip(cards, children, strict=True)}
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            shutdown(children, stop="release")
    check(
        all(sha(local(path, k)) == h for k, h in doc["files"].items()),
        "Student changed during evaluation preflight",
    )
    return dict(driver=monitor.data, engines=engines, commit=source_commit())


def admit_student(args, doc, equipment, folder, ticket, context, signature):
    from research.runtime_policy import guarded, publish

    def validate(proof, cards):
        drivers, engines = proof["driver"], proof["engines"]
        cfg = doc["engine"]["engine"]
        check(
            proof["signature"] == signature
            and proof["context"] == context
            and proof["model"] == doc["model"]
            and len(cards) == len(equipment) == args.eval_gpus
            and set(drivers) == set(engines) == set(cards)
            and all(
                drivers[d]["uuid"] == gpu[0]
                and drivers[d]["min_free"] >= 4096 * 1024**2
                and engines[d]["device"] == d
                and engines[d]["adapter_sha"] == doc["files"][WEIGHT]
                and engines[d]["finite"]
                and not engines[d]["training"]
                and engines[d]["max_seqs"] == cfg["max_num_seqs"]
                and engines[d]["kv_tokens"] >= engines[d]["window"] == cfg["maxlen"]
                for d, gpu in zip(cards, equipment, strict=True)
            ),
            "invalid independent evaluation preflight",
        )

    with reserve(args.eval_gpus) as cards:
        if not args.fresh_compile_cache and ticket.exists():
            record = guarded(ticket)
            if record != dict(status="RECHECK_REQUIRED"):
                body = record["body"]
                check(record["sha"] == digest(body), "evaluation ticket integrity")
                validate(body, cards)
                tm.event("admission_reused", context=context)
                return True
        publish(ticket, dict(status="RECHECK_REQUIRED"))
        proof = tm.call("admission", probe_student, folder, cards, doc)
        check(proof["commit"] == doc["identity"]["source"], "evaluation code drift")
        proof.update(context=context, signature=signature, model=doc["model"])
        validate(proof, cards)
        write(folder / f"preflight-{time.time_ns()}.json", proof, True)
        publish(ticket, dict(body=proof, sha=digest(proof)))
        tm.event("admission_full", context=context)
        return False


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
