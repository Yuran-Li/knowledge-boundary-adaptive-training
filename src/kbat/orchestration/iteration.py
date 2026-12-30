"""Single-batch boundary for the opt-in I-SDPO candidate, not a second job controller."""

from ..common import check, digest
from ..science.recipes import Recipe, I_METHODS
from ..science.batch import Routing
from ..isdpo import inputs
from ..isdpo.step import update
from .interfaces import Runtime, logical_ranks
from .state import identity


def consume(
    plan,
    source,
    net,
    opt,
    cursor,
    tok,
    rows,
    batch,
    slot_rows,
    runtime: Runtime,
    *,
    execute=logical_ranks
):
    """Use a prevalidated order/roster supplied by the data adapter. No training loop."""
    recipe = Recipe.resolve(plan)
    check(recipe.method in I_METHODS, "candidate method")
    expected = identity(recipe, source)
    cursor.bind(expected, net)
    cfg = plan["recipe"]
    step, version = cursor.consumed + 1, cursor.version
    check(batch["step"] == step and len(batch["index"]) == 16, "batch order")
    pairs = [inputs.encode(tok, rows[i], cfg) for i in batch["index"]]
    items = inputs.slots(cfg, pairs, step, version)
    check(len(slot_rows) == 128 and len({s.key for s in items}) == 128, "slot roster")
    for j, (s, r) in enumerate(zip(items, slot_rows, strict=True)):
        check(
            (r["seed"], r["slot"], r["step"], r["prompt_sha"])
            == (s.seed, j, step, digest(s.prompt)),
            "slot order",
        )
    fp = runtime.synchronize(step, version, net)
    keys = [s.key for s in items]
    binding = dict(
        step=step,
        version=version,
        adapter=fp,
        behavior=cfg["behavior"],
        roster=digest(slot_rows),
        keys=keys,
    )
    shared = inputs.shared_answers(recipe, step, version, binding, items, runtime.reuse)
    delivered = runtime.rollout(step, items, shared, fp)
    inputs.validate_rollout(items, delivered, step, fp, shared)
    receipt = runtime.score(step, items, delivered)
    request = dict(step=step, version=version, batch=batch, keys=keys, fp=fp)
    check(
        receipt["version"] == cfg["reward_version"]
        and receipt["rule"] == plan["scorer"]
        and receipt["request"] == digest(request)
        and receipt["auto"] == runtime.auto_sha(step),
        "Native-Minimal binding",
    )
    tags = receipt["rewards"]
    route = Routing.bind(recipe, pairs, delivered.answers, tags)
    route.verify(receipt)
    lp, sources = inputs.old_probabilities(
        route.jobs, items, delivered, step, runtime.prefill
    )
    gate, _ = update(
        plan,
        net,
        opt,
        cursor,
        pairs,
        delivered.answers,
        tags,
        lp,
        sources,
        receipt=receipt,
        execute=execute,
        acknowledge=runtime.acknowledge,
    )
    runtime.commit(cursor.snapshot(expected, net, opt, cfg), gate)
    return gate
