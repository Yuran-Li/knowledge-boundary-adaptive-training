"""One admitted batch, from the bound behavior policy to the in-memory update."""

from ..common import digest, check
from ..science.batch import Routing
from ..isdpo import inputs
from ..unified import telemetry as tm
from ..unified.update import Update
from .interfaces import Rollout, Runtime


def consume(recipe, plan, net, opt, s, svc: Runtime, adapter):
    """The controller publishes only after the NEXT adapter has also been acknowledged."""
    cfg = plan["recipe"]
    step, version = len(s.history) + 1, svc.behavior_version
    tm.step(step)
    batch, pairs, roster = tm.call("host_batch", svc.read_batch, step)
    check(
        batch["step"] == step and len(batch["index"]) == len(set(batch["index"])) == 16,
        "cursor",
    )
    items = inputs.slots(cfg, pairs, step, version)
    keys = [x.key for x in items]
    check(len(set(keys)) == len(roster) == 128, "slot count")
    for j, (slot, row) in enumerate(zip(items, roster, strict=True)):
        check(
            (row["slot"], row["step"], row["seed"], row["prompt_sha"])
            == (j, step, slot.seed, digest(slot.prompt)),
            "slot roster",
        )
    bound = dict(
        step=step,
        version=version,
        adapter=adapter,
        behavior=cfg["behavior"],
        roster=digest(roster),
        keys=keys,
    )
    svc.bind(batch, pairs, items, bound)
    shared = inputs.shared_answers(
        recipe,
        step,
        version,
        bound,
        items,
        svc.reuse,
        siblings=svc.siblings,
        first_only=cfg["epochs"] > 1,
    )
    missing = {j: x for j, x in enumerate(items) if x.key not in shared}
    evidence = {
        j: dict(sample=shared[x.key], claimed=False, raw=None)
        for j, x in enumerate(items)
        if j not in missing
    }
    if missing:
        fresh = tm.call("generation", svc.generate, step, adapter, missing)
        check(
            fresh.keys() == missing.keys()
            and all(v["claimed"] for v in fresh.values()),
            "generation coverage",
        )
        evidence.update(fresh)
    delivery = Rollout(
        adapter,
        [evidence[j]["sample"]["record"]["token_ids"] for j in range(128)],
        evidence,
    )
    inputs.validate_rollout(items, delivery, step, adapter, shared)
    lengths = sorted(map(len, delivery.answers))
    tm.event(
        "lengths",
        tokens=sum(lengths),
        reused=len(shared),
        longest=lengths[-1],
        distribution=lengths,
    )
    receipt = tm.call("scoring_wait", svc.score, step, items, delivery)
    request = dict(step=step, version=version, batch=batch, keys=keys, fp=adapter)
    check(
        (receipt["version"], receipt["rule"], receipt["request"], receipt["auto"])
        == (
            cfg["reward_version"],
            plan["scorer"],
            digest(request),
            svc.auto_sha(step),
        ),
        "scorer binding",
    )
    tags = receipt["rewards"]
    route = tm.call("router", Routing.bind, recipe, pairs, delivery.answers, tags)
    route.verify(receipt)
    online = getattr(svc, "online_f2", None)
    if online is not None:
        check(cfg["online_f2"] == online.spec, "online policy binding")
        route, disclosure = online.transform(batch, route, keys, delivery.answers, cfg)
    width = svc.profile.get("logical", cfg["train_devices"])
    lp, sources = inputs.old_probabilities(
        route.jobs, items, delivery, step, svc.prefill, width=width
    )
    lp_files = svc.record_probabilities(items, delivery, lp, sources)
    op = Update(
        recipe,
        plan,
        net,
        opt,
        s,
        route,
        tags,
        lp,
        sources,
        svc.buffer,
        width=width,
    )
    policy = svc.profile.get("placement", "original")
    if policy != "original":
        from ..unified.balance import place, estimates

        with tm.span("placement_compute"):
            costs = estimates(route.jobs, delivery.answers, recipe)
            op.parts = place(route.jobs, costs, policy, width=len(op.parts))
        tm.event(
            "placement",
            policy=policy,
            groups=[[v[0] for v in part] for part in op.parts],
        )
    report, reduced = op.apply(
        lambda parts, calc: svc.execute(op, parts, calc), svc.acknowledge
    )
    extra = (
        dict(diagnostics=svc.diagnostics(op, reduced))
        if hasattr(svc, "diagnostics")
        else {}
    )
    if online is not None:
        extra["online_f2"] = disclosure
    return report, dict(
        **extra,
        request=digest(request),
        binding=digest(bound),
        reused=sorted(shared),
        answers=digest(delivery.answers),
        receipt=digest(receipt),
        gate=digest(report),
        sources=digest(sources),
        lp_files=lp_files,
        before=version,
        after=s.version,
    )
