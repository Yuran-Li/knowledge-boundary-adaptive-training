"""Candidate model handoff and read-only LoRA evaluation plans. Never generate or regrade."""

from ..common import check, digest
from ..baseline import core
from ..baseline.evaluation import compile_inputs
from ..evaluation.protocol import generation


def handoff(plan, ident, state, head, suite):
    check(
        state.cursor == 64 and state.updates > 0 and suite in core.SUITES,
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
        and model["steps"] == 64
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
