"""One synchronous five-recipe lifecycle. All external effects are explicit."""

from . import telemetry as tm

import torch
from research.scientific_config import resolve
from ..common import digest, check
from ..science.batch import Routing
from ..isdpo import inputs
from ..orchestration.interfaces import Rollout
from ..orchestration.state import adamw
from .state import State, Journal, identity, parameters, publish
from .update import Update, strategy
from .evaluation import handoff


def reuse(recipe, step, version, binding, items, service):
    if recipe.reuse != "baseline_bind":
        return inputs.shared_answers(
            recipe, step, version, binding, items, service.reuse
        )
    # Baselines scan committed sibling runs and allow an entirely cold first batch.
    found = {}
    for src in service.siblings(step):
        if src["commit"]["before"] != version:
            check(step != 1, "initial LoRA mismatch")
            continue
        check(
            src["bound"] == binding
            and src["row_sha"] == src["commit"]["row"]
            and src["row"]["keys"] == binding["keys"],
            "sibling identity",
        )
        for item in items:
            k = item.key
            if k not in src["claims"]:
                continue
            check(
                src["claims"][k]
                == dict(
                    seed=item.seed,
                    version=version,
                    prompt=digest(item.prompt),
                    step=step,
                ),
                "claim",
            )
            y = src["records"][k]
            check(
                y["sha"] == digest(y["record"])
                and y["record"]["adapter_sha"] == binding["adapter"]
                and found.setdefault(k, y) == y,
                "shared sample",
            )
        if len(found) == 128:
            break
    return found


class Trainer:
    def __init__(self, method, run, source, root, service, suite="level1"):
        self.recipe, self.plan = resolve(method)
        self.cfg = self.plan["recipe"]
        self.service = service
        self.root, self.suite = root, suite
        self.ident = identity(
            run, self.plan, source, dict(**service.profile, suite=suite)
        )
        self.policy = strategy(self.recipe)
        self.net = service.build(self.plan, self.recipe)
        if hasattr(service, "optimizer"):
            self.opt = service.optimizer(parameters(self.net), self.cfg)
        else:
            self.opt = adamw(parameters(self.net), self.cfg)
        self.state = State.start(self.net, self.policy.ema)
        if hasattr(service, "streams"):
            self.state.streams = service.streams

    def sync(self):
        s = self.state
        version = s.version
        fp, acks = tm.call(
            "lora_sync", self.service.sync, s.cursor + 1, version, self.net
        )
        width = self.service.profile["rollout"]
        check(
            bool(fp) and acks == [(i, s.cursor + 1, version, fp) for i in range(width)],
            "missing or stale LoRA ACK",
        )
        return fp

    def execute(self, parts, calculate):
        rows = []
        with torch.random.fork_rng(devices=[]):
            for rank, part in enumerate(parts):
                torch.set_rng_state(self.state.streams[rank])
                rows.extend(calculate(rank, part))
                self.state.streams[rank] = torch.get_rng_state()
        return rows

    def batch(self, adapter):
        svc, s = self.service, self.state
        step, version = s.cursor + 1, getattr(svc, "behavior_version", s.version)
        tm.step(step)
        batch, pairs, roster = tm.call("host_batch", svc.read_batch, step)
        check(batch["step"] == step and len(set(batch["index"])) == 16, "cursor")
        items = inputs.slots(self.cfg, pairs, step, version)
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
            behavior=self.cfg["behavior"],
            roster=digest(roster),
            keys=keys,
        )
        svc.bind(batch, pairs, items, bound)
        shared = reuse(self.recipe, step, version, bound, items, svc)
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
                self.cfg["reward_version"],
                self.plan["scorer"],
                digest(request),
                svc.auto_sha(step),
            ),
            "scorer binding",
        )
        tags = receipt["rewards"]
        route = tm.call(
            "router", Routing.bind, self.recipe, pairs, delivery.answers, tags
        )
        route.verify(receipt)
        lp, sources = inputs.old_probabilities(
            route.jobs, items, delivery, step, svc.prefill
        )
        lp_files = (
            svc.record_probabilities(items, delivery, lp, sources)
            if hasattr(svc, "record_probabilities")
            else {}
        )
        op = Update(
            self.recipe,
            self.plan,
            self.net,
            self.opt,
            s,
            route,
            tags,
            lp,
            sources,
            getattr(svc, "buffer", None),
        )
        policy = svc.profile.get("placement", "original")
        if policy != "original":
            from .balance import place, estimates

            costs = estimates(route.jobs, delivery.answers, self.recipe)
            op.parts = place(route.jobs, costs, policy)
            tm.event(
                "placement",
                policy=policy,
                groups=[[v[0] for v in part] for part in op.parts],
            )
        report, _ = op.apply(
            (
                (lambda parts, calc: svc.execute(op, parts, calc))
                if hasattr(svc, "execute")
                else self.execute
            ),
            svc.acknowledge,
        )
        fp = self.sync()
        return fp, dict(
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
            adapter=fp,
        )

    def run(self, through=64, resume=False):
        check(1 <= through <= 64, "bounded prefix")
        with Journal(self.root, self.ident) as log:
            packet = log.load(resume, getattr(self.service, "verify_evidence", None))
            if packet:
                self.state = State.restore(
                    packet, self.ident, self.net, self.opt, self.cfg, self.policy.ema
                )
                check(self.state.cursor <= through, "cursor past requested end")
            fp = self.sync()
            if packet:
                check(fp == packet["transaction"]["adapter"], "restored adapter")
                with tm.span("export"):
                    self.service.backup(log.export())
            while self.state.cursor < through:
                tm.step(self.state.cursor + 1)
                fp, tx = tm.call("batch", self.batch, fp)
                tm.call(
                    "commit",
                    log.commit,
                    self.state.capture(self.net, self.opt, self.cfg, self.ident, tx),
                )
                with tm.span("export"):
                    self.service.backup(log.export())
            if self.state.cursor == 64 and self.state.updates:
                model = handoff(
                    self.plan, self.ident, self.state, log.parent, self.suite
                )
                if hasattr(self.service, "seal"):
                    model = self.service.seal(model)
                publish(log.root / "model.json", model)
                self.service.evaluate(model)
            return dict(
                cursor=self.state.cursor,
                updates=self.state.updates,
                version=self.state.version,
                head=log.parent,
                identity=self.ident,
            )
