"""One synchronous five-recipe lifecycle. All external effects are explicit."""

from . import telemetry as tm
from contextlib import nullcontext

from research.scientific_config import resolve
from ..common import check, digest, read
from ..orchestration.interfaces import TrainingRuntime
from ..orchestration.iteration import consume
from ..science.operators import strategy
from .state import State, Journal, identity, parameters, logical_width
from .evaluation import handoff, finalize
from .device import export_epoch


class Trainer:
    def __init__(
        self, method, run, source, root, service: TrainingRuntime, suite="level1"
    ):
        self.recipe, self.plan = resolve(
            method,
            suite=suite,
            platform=service.profile.get("platform", "lab"),
            epochs=service.profile.get("epochs", 1),
        )
        online = getattr(service, "online_f2", None)
        if online is not None:
            self.recipe, self.plan = online.configure(self.plan, service.profile)
        self.cfg = self.plan["recipe"]
        self.service = service
        self.root, self.suite = root, suite
        self.ident = identity(
            run, self.plan, source, dict(**service.profile, suite=suite)
        )
        self.policy = strategy(self.recipe)
        self.net = service.build(self.plan, self.recipe)
        ps = parameters(self.net)
        device = self.ident["backend_identity"] == "unified_cuda/1"
        check(ps and all(p.is_cuda == device for p in ps), "model backend")
        self.opt = service.optimizer(ps, self.cfg)
        check(
            bool(self.opt.param_groups[0].get("fused")) == device, "optimizer backend"
        )
        check(len(service.streams) == logical_width(service.profile), "rank RNG count")
        self.state = State.start(self.net, self.policy.ema, service.streams)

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

    def batch(self, adapter):
        _, tx = consume(
            self.recipe,
            self.plan,
            self.net,
            self.opt,
            self.state,
            self.service,
            adapter,
        )
        tx["adapter"] = self.sync()
        return tx["adapter"], tx

    def run(self, through=None, resume=False, *, loaded=None):
        end = self.cfg["steps"]
        if through is None:
            through = end
        check(1 <= through <= end, "bounded prefix")
        with (
            nullcontext(loaded[0]) if loaded else Journal(self.root, self.ident)
        ) as log:
            packet = (
                loaded[1] if loaded else log.load(resume, self.service.verify_evidence)
            )
            check(log.ident == self.ident, "launch identity")
            if packet:
                with tm.span("restore_install"):
                    self.state = State.restore(
                        packet,
                        self.ident,
                        self.net,
                        self.opt,
                        self.cfg,
                        self.policy.ema,
                    )
                check(self.state.cursor <= through, "cursor past requested end")
            request = log.root / "PAUSE"
            if packet and request.exists():
                token = read(request)
                check(
                    token["identity"] == digest(self.ident)
                    and 0 < token["after"] <= log.n,
                    "foreign pause request",
                )
                request.rename(
                    log.root / f".resumed-{log.n:03}-{request.stat().st_ino}"
                )
            fp = self.sync()
            if packet:
                check(fp == packet["transaction"]["adapter"], "restored adapter")
                with tm.span("export"):
                    export_epoch(self.root, self.plan, self.ident, log.n)
                    self.service.backup(log.export())
            while self.state.cursor < through:
                if request.exists():
                    check(
                        log.n > 0 and read(request)["identity"] == digest(self.ident),
                        "unbound pause",
                    )
                    return dict(
                        status="PAUSED",
                        cursor=log.n,
                        updates=self.state.updates,
                        version=self.state.version,
                        head=log.parent,
                        identity=self.ident,
                    )
                tm.step(self.state.cursor + 1)
                if getattr(self.service, "ledger", None):
                    from .continuity import space

                    space(
                        self.root,
                        self.service.args.backup,
                        self.ident["method"],
                        log.n,
                        through,
                        admission=False,
                    )
                    self.service.ledger.begin("train")
                fp, tx = tm.call("batch", self.batch, fp)
                tm.call(
                    "commit",
                    log.commit,
                    tm.call(
                        "capture",
                        self.state.capture,
                        self.net,
                        self.opt,
                        self.cfg,
                        self.ident,
                        tx,
                    ),
                )
                with tm.span("export"):
                    export_epoch(self.root, self.plan, self.ident, log.n)
                    self.service.backup(log.export())
                    if (
                        self.ident.get("runtime", {})
                        .get("checkpoint", {})
                        .get("collect_on_commit")
                    ):
                        from research.checkpoints import after_commit

                        ledger = self.service.ledger.state
                        check(
                            ledger["pending"] is None and ledger["head"] == log.parent,
                            "publication pending",
                        )
                        tm.event(
                            "retention",
                            **after_commit(
                                log, self.service.args.backup, ledger["point"]
                            ),
                        )
            if self.state.cursor == end and self.state.updates:
                model = handoff(
                    self.plan, self.ident, self.state, log.parent, self.suite
                )
                model = self.service.seal(model)
                finalize(log.root, model, log.parent)
                self.service.evaluate(model)
            return dict(
                cursor=self.state.cursor,
                updates=self.state.updates,
                version=self.state.version,
                head=log.parent,
                identity=self.ident,
            )
