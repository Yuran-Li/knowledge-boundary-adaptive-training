"""Candidate model handoff and read-only LoRA evaluation plans. Never generate or regrade."""

from contextlib import contextmanager
from ..common import check, digest
from ..baseline import core
from . import epochs
from ..baseline.evaluation import compile_inputs
from ..evaluation.protocol import generation


def handoff(plan, ident, state, head, suite, *, epoch_end=False):
    check(
        0 < state.cursor <= plan["recipe"]["steps"] == epochs.total(ident)
        and (
            state.cursor == plan["recipe"]["steps"]
            or (epoch_end and state.cursor % epochs.BATCHES == 0)
        )
        and 0 < state.updates <= state.cursor
        and suite in core.SUITES,
        "unfinished or empty model",
    )
    check(ident["plan"] == digest(plan), "foreign plan")
    spec = core.cfg(suite)
    return dict(
        kind="lora",
        source="unified_cpu",
        identity=ident,
        weight_id=state.version,
        model=plan["model"],
        base=plan["model_config"]["base"],
        tokenizer=plan["tokenizer"],
        template=plan["template"],
        method_id=plan["recipe"]["method_id"],
        steps=state.cursor,
        updates=state.updates,
        checkpoint=head,
        suite=suite,
        spec=spec,
        engine=plan["evaluation"]["engine"],
        dataset=digest(core.cfg("data.lock")),
        scorer_versions=plan["evaluation"]["versions"],
        training_scorer=plan["scorer"],
        generation_namespace=digest(
            [
                state.version,
                plan["tokenizer"],
                plan["template"],
                plan["evaluation"]["engine"],
            ]
        ),
        result_manifest="pending",
        report_manifest="pending",
        status="GPU_RUNTIME_PENDING",
    )


def requests(model, compiled=None):
    suite = model["suite"]
    check(
        model["kind"] == "lora"
        and 0 < model["steps"] <= epochs.total(model["identity"])
        and model["steps"] % epochs.BATCHES == 0
        and model["updates"] > 0
        and model["method_id"] == model["identity"]["method_id"]
        and model["spec"] == core.cfg(suite)
        and model["engine"] == core.cfg(model["model"])["eval"]
        and model["dataset"] == digest(core.cfg("data.lock")),
        "evaluation binding",
    )
    data, pilot = compile_inputs(model["model"]) if compiled is None else compiled
    tasks = []
    for (uid, draw), (bench, original, x) in data.items():
        if suite == "level1" and (uid, draw) not in pilot:
            continue
        check(x["slot"] == digest([uid, draw]) and x["cap"] == 8192, "slot identity")
        tasks.append(
            dict(
                id=uid,
                draw=draw,
                bench=bench,
                original=original,
                key=generation(model, x),
                request=x,
                scorer=model["spec"]["scorers"][bench],
                budgets=model["spec"]["budgets"],
            )
        )
    check(
        len(tasks)
        == len({r["key"] for r in tasks})
        == sum(n * k for n, k in model["spec"]["benchmarks"].values()),
        "suite coverage",
    )
    return tasks


def finalize(root, model, head):
    """Verify both participants before adding either. handoff.json commits the pair."""
    from .state import publish
    from ..common import read, local, js
    import json

    pair = [
        (local(root, "model.json"), json.loads(js(model))),
        (local(root, "handoff.json"), dict(model=digest(model), head=head)),
    ]
    for path, expected in pair:
        check(
            not path.exists() or read(path) == expected, "conflicting terminal evidence"
        )
    for path, expected in pair:
        if not path.exists():
            publish(path, expected)


def cached(root, key):
    """Read a complete two-budget slot without mutating the checkout's shared SQLite."""
    from ..common import local, read
    import orjson

    f = local(root, "evaluation/cache/" + key + ".json")
    if not f.exists():
        return None
    doc = read(f)
    body = doc["body"]
    check(doc["sha"] == digest(body) and body["key"] == key, "cache capsule")
    raw = body["content"].encode()
    answer = orjson.loads(raw)
    from ..evaluation.protocol import validate

    validate(answer, 8192)
    pair = {}
    check(len(body["scores"]) == 2, "duplicate cached view")
    for item in body["scores"]:
        row = item["row"]
        cap = row["budget"]
        check(
            row["key"] == key
            and row["output"] == digest(raw)
            and row["ids_sha"] == digest(answer["token_ids"][:cap])
            and row["score_key"] == item["identity"]
            and item["checksum"] == digest(row),
            "cached view identity",
        )
        pair[cap] = item
    check(set(pair) == {4096, 8192}, "incomplete cached views")
    return pair


def save_slot(root, key, content, pair):
    from ..common import local
    from .device import immutable

    body = dict(
        key=key, content=content.decode(), scores=[pair[c] for c in (4096, 8192)]
    )
    dest = local(root, "evaluation/cache/" + key + ".json")
    immutable(dest, dict(body=body, sha=digest(body)))
    return digest(body)


def cache_root(root, keys):
    from ..common import read, local

    return digest(
        [read(local(root, "evaluation/cache/" + k + ".json"))["sha"] for k in keys]
    )


ISD_REVISIONS = {
    "isdpo": "a5259cd2418c3db4370d6c7c629156a396341b24",
    "isdpo-kbat": "215413a97649e593554deb3f3b2376f3df61ea15",
}


def archived_epoch(path, model, original):
    """Resolve a Lab checkpoint view only through its verified publication index."""
    from research import journal as j, unified_archive
    from ..handoff import CONFIG, WEIGHT

    folder = path.parent
    vault = path.resolve(strict=True).parent.parent
    point = j.pointer(vault)
    check(
        point and (folder.parent / "VERIFIED").resolve() == vault / "VERIFIED",
        "missing Lab VERIFIED receipt",
    )
    ident, step = model["identity"], model["steps"]
    receipt = j.get(vault / "verified-points" / point)
    index = unified_archive.index(
        dict(
            run=ident["run_id"],
            instance=folder.parents[1].name,
            generation=folder.parent.name,
            identity=receipt["identity"],
        ),
        vault,
        point,
    )
    names = [f"epoch-{step // epochs.BATCHES:03}"]
    if step == epochs.total(ident):
        names.append("final")
    check(
        receipt["point"] == point
        and receipt["batch"] == index["manifest"]["generation"]
        and index["phase"] in ("trained", "archived")
        and folder.name in names
        and index["manifest"]["identity"] == ident,
        "wrong Lab epoch or training identity",
    )
    files = index["files"]
    prefix = epochs.model_dir(step) + "/"
    sources = {}
    for name in ("model.json", CONFIG, WEIGHT):
        key = files[prefix + name]
        obj = j.file(j.obj(vault, key))
        check(
            (folder / name).resolve(strict=True) == obj
            and key == (original if name == "model.json" else model["files"][name])
            and obj.stat().st_size == index["sizes"][key],
            "Lab epoch object mismatch",
        )
        sources[name] = obj
    record = files[f"step-{step:03}/commit.json"]
    data = j.raw(j.obj(vault, record))
    check(
        digest(data) == record and j.parse(data) == model["commit"],
        "Lab epoch commit mismatch",
    )
    return sources


@contextmanager
def evaluation_storage(root):
    """Keep the frozen SQLite and scoring writers in this standalone CLI's store."""
    from ..baseline import live
    from ..evaluation import cache
    from ..common import local

    previous = cache.ROOT, live.ROOT
    try:
        cache.ROOT = live.ROOT = local(root, "runtime")
        yield
    finally:
        cache.ROOT, live.ROOT = previous


def exported_student(path, doc, method, plan):
    """Read the original kbat.model/1 and its step-64 receipts in place."""
    from research import records
    from .. import handoff as native
    from ..baseline.models import bind
    from ..common import read, sha, local
    from .device import seal

    root = path.parent.parent
    done = read(local(root, "complete.json"))
    commit = read(local(root, "commit-064.json"))
    row = local(root, "step-064.json")
    step = read(row)
    recipe = plan["recipe"]
    check(
        doc["schema"] == native.SCHEMA
        and doc["source"] == "training"
        and doc["kind"] == "lora"
        and doc["adapter"] == "."
        and doc["method_id"] == recipe["method_id"]
        and doc["config_sha"] == digest(recipe)
        and doc["provenance_sha"] == native.provenance(doc)
        and (doc["base"], doc["tokenizer"], doc["template"]) == core.profile(core.Q)
        and done["manifest_sha"] == sha(path)
        and done["weight_id"] == doc["weight_id"]
        and doc["steps"] == commit["step"] == step["step"] == 64
        and 0 < commit["updates"] == step["updates"] <= 64
        and commit["row"] == sha(row)
        and commit["version"] == step["post_version"]
        and step["sync_sha"] == doc["files"][native.WEIGHT],
        "not a completed Qwen Student export",
    )
    if method in records.ISD_METHODS:
        check(
            doc["run_id"] == records.ISD + "-" + records.ARM
            and doc["code"] == ISD_REVISIONS[method]
            and all(done[k] == v for k, v in doc.items()),
            "private I-SDPO producer",
        )
    else:
        check(
            doc["baseline"] == bind(core.Q, method, doc["run_id"], commit["updates"])
            and doc["files"] == read(local(root, "final-files.json"))
            and done["version"] == commit["version"]
            and done["updates"] == commit["updates"],
            "baseline producer",
        )
    for name in (native.WEIGHT, native.CONFIG):
        local(path.parent, name)
    # Use the same fixed-rank, full-file checks as the unified CUDA handoff.
    checked = seal(dict(doc, engine=plan["evaluation"]["engine"]), path.parent)
    check(
        checked["files"] == doc["files"] and checked["weight_id"] == doc["weight_id"],
        "Student LoRA changed",
    )
    return commit["updates"], digest(commit), path.parent


def issued(state, keys):
    """Old ledgers only recorded intent, so their ambiguous keys stay blocked."""
    if state.get("pending") != "eval":
        return set()
    if "issued_mask" not in state:
        return set(state.get("evaluation_keys", ()))
    n = state["planned"]
    mask = int(state["issued_mask"], 16)
    check(
        0 <= mask < 1 << n and n <= len(keys) and digest(keys[:n]) == state["order"],
        "changed evaluation plan",
    )
    return {key for i, key in enumerate(keys[:n]) if mask & (1 << i)}


class EvaluationClaims:
    """Persist only registered slots before either scheduler can submit them."""

    def __init__(self, cache, ledger, keys, known):
        self.cache, self.ledger = cache, ledger
        self.positions = {k: i for i, k in enumerate(keys)}
        self.mask = sum(1 << self.positions[k] for k in known)
        ledger.save(
            pending="eval",
            planned=len(keys),
            order=digest(keys),
            issued_mask=hex(self.mask),
            evaluation_keys=[],
        )

    def __getattr__(self, name):
        return getattr(self.cache, name)

    def mark(self, keys):
        for key in keys:
            self.mask |= 1 << self.positions[key]
        self.ledger.save(issued_mask=hex(self.mask))

    def claim(self, key, owner):
        ok = self.cache.claim(key, owner)
        if ok:
            self.mark([key])
        return ok

    def register(self, keys, owner):
        self.cache.register(keys, owner)
        self.mark(keys)


def fixed_slots(tasks):
    """Subset of real Level 2 slots, pinned before the first device dispatch."""
    from ..common import ROOT, read, sha

    path = ROOT / "configs/research/g3-fixed.json"
    check(
        sha(path) == "03a45ce02e6a17f23869441c506ec4eeaf2992d639451a4225d7524525710a6d",
        "changed G3 selection",
    )
    spec = read(path)
    check(
        sha(core.asset("level2/roster.jsonl")) == spec["roster_sha256"]
        and len(tasks) == 24048,
        "G3 roster",
    )
    selected = []
    for bench, pick in spec["selection"].items():
        for j, seed in enumerate(pick["seeds"]):
            t = tasks[8 * (pick["line"] - 1) + j]
            req = t["request"]
            check(
                (t["bench"], t["id"], t["draw"]) == (bench, pick["id"], j)
                and req["seed"] == seed
                and req["cap"] == pick["cap"] == 8192
                and req["slot"] == digest([pick["id"], j])
                and t["budgets"] == [4096, 8192]
                and t["scorer"] == core.cfg("level2")["scorers"][bench],
                "G3 slot mismatch",
            )
            selected.append(t)
    check(len({t["key"] for t in selected}) == len(selected) == 48, "G3 coverage")
    return selected
