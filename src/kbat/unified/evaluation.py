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
