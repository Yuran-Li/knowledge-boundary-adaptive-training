"""Live ports of the unified lifecycle. Model imports follow device admission."""

from . import telemetry as tm

from pathlib import Path
import os, shutil, json, tempfile
import torch
from ..common import sha, check, digest, read, lines, write, js, local
from ..handoff import CONFIG, WEIGHT, check_adapter
from ..devices import envgpu
from ..baseline import core, loader
from ..science.batch import Routing
from ..isdpo.objective import flat
from . import workers, pipeline, balance, residency, epochs
from .replica import replicate, copy
from .history import ARMS
from .state import sync as fsync


def immutable(path, value):
    if path.exists():
        check(read(path) == json.loads(js(value)), "immutable evidence " + path.name)
    else:
        write(path, value, True)


def publish_adapter(path, save, validate):
    """Only a complete checked PEFT pair may become visible to samplers."""
    check(path.resolve() == path and not path.exists(), "adapter destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".adapter-", dir=path.parent))
    saved = save(stage)
    validate(stage)
    for f in (CONFIG, WEIGHT):
        fsync(stage / f)
    fsync(stage)
    os.rename(stage, path)
    fsync(path.parent)
    return saved


class Device:
    def __init__(self, args, ids, raw, profile):
        self.args, self.ids, self.raw, self.profile = args, ids, raw, profile
        self.root = args.store
        self.train, self.roll = [], []
        self.shared = bool(profile.get("hybrid"))
        self.prepared = None
        self.ledger = None
        self.archive = getattr(args, "archive", None)
        recovery = self.root / "recovery.json"
        self.replay_step = (
            read(recovery).get("replay", {}).get("record", {}).get("cursor")
            if recovery.exists()
            else None
        )

    def inputs(self, plan, recipe):
        self.cfg, self.recipe = plan["recipe"], recipe
        self.rows, self.order, _ = loader.dataset(self.cfg)
        self.order = epochs.order_for(self.order, self.cfg["epochs"], self.cfg["seed"])
        check(digest(self.order) == plan["order"], "training order")
        self.tok = core.tokenizer(core.Q)
        self.roster = list(lines(core.asset(core.Q + "/train_slots.jsonl")))
        self.roster = epochs.roster_for(
            self.order, self.roster, self.cfg["rollout_seed"]
        )
        check(len(self.roster) == plan["budget"]["slots"], "roster")
        if self.profile.get("rollout_order") == "length":
            self.strata = {
                r["id"]: r["layer"]
                for r in core.table("build/membership.csv")
                if r["status"] == "selected"
            }

    def build(self, plan, recipe):
        from ..baseline import runtime

        self.inputs(plan, recipe)
        shape = (129 + int(bool(self.raw)), 132120576)
        check(shutil.disk_usage("/dev/shm").free >= 72 * 1024**3, "shared memory")
        self.buffer = torch.empty(shape, dtype=torch.float32).share_memory_()
        width = self.profile["train"]
        rollout = self.ids if self.shared else self.ids[width:]
        check(len(rollout) == self.profile["rollout"], "rollout topology")
        for d in rollout:
            self.roll.append(
                workers.Child(
                    d,
                    workers.rollout_rank,
                    core.snapshot(core.Q),
                    self.raw,
                    self.shared,
                )
            )
        if self.shared:
            # vLLM profiles an otherwise idle GPU. Start trainers only once all
            # engines have finished sizing their pools and released KV pages.
            for child in self.roll:
                child.ready()
            self.step, self.fp = 0, None
            residency.transition(self.roll, "sleep", self.step, self.fp)
        for rank, d in enumerate(self.ids[1:width], 1):
            self.train.append(
                workers.Child(
                    d,
                    workers.train_rank,
                    rank,
                    recipe,
                    self.cfg,
                    self.buffer,
                    runtime.STOPS,
                    self.shared,
                )
            )
        os.environ.update(envgpu(self.ids[0]))
        if not self.shared:
            for child in self.roll:
                child.ready()
        net, ps, _, _ = tm.call("model_load", runtime.setup)
        torch.cuda.manual_seed(42)
        check(
            runtime.fingerprint(runtime.adapter(net)) == self.cfg["initial"],
            "initial LoRA",
        )
        if self.raw:
            self.initial = flat(ps).cpu()
        self.frozen = [(p, p._version) for p in net.parameters() if not p.requires_grad]
        self.streams = [torch.cuda.get_rng_state()] + [
            torch.tensor(list(c.ready()[0]), dtype=torch.uint8) for c in self.train
        ]
        return net

    def optimizer(self, ps, c):
        return torch.optim.AdamW(
            ps,
            lr=c["lr"],
            betas=tuple(c["adamw_betas"]),
            weight_decay=c["weight_decay"],
            eps=c["eps"],
            fused=True,
        )

    def read_batch(self, step):
        if self.prepared:
            value = self.prepared.result()
            self.prepared = None
            check(value[0]["step"] == step, "host cursor")
            return value
        return self.prepare_batch(step)

    def prepare_batch(self, step):
        b = self.order[step - 1]
        pairs = [
            core.prompt_pair(self.tok, core.Q, self.cfg, self.rows[i])
            for i in b["index"]
        ]
        roster = self.roster[(step - 1) * 128 : step * 128]
        check(
            all(r["id"] == b["ids"][j // 8] for j, r in enumerate(roster)), "roster ids"
        )
        return b, pairs, roster

    def sync(self, step, version, net):
        from ..baseline import runtime
        from safetensors.torch import load_file

        check(all(p._version == old for p, old in self.frozen), "backbone changed")
        if self.shared:
            tm.call("train_release", residency.release, net)
            residency.transition(self.roll, "wake", self.step, self.fp)
        self.behavior_version = runtime.fingerprint(runtime.adapter(net))
        path = self.root / "online" / f"step-{step:03}"
        check(path.resolve() == path, "indirect adapter")

        def validate(folder):
            check_adapter(folder, base=core.cfg(core.Q)["base"], fixed=True)

        initial = None
        if step == 1 and self.archive:
            initial = self.archive.path(ARMS[0], "online/step-001/" + WEIGHT).parent
            self.archive.path(ARMS[0], "online/step-001/" + CONFIG)

        def save(folder):
            if initial is None:
                return runtime.save(net, folder, self.behavior_version)
            for f in (CONFIG, WEIGHT):
                copy(initial / f, folder / f, sha(initial / f))
            return None

        saved = None
        if path.exists():
            validate(path)
            if initial:
                check(
                    all(sha(path / f) == sha(initial / f) for f in (CONFIG, WEIGHT)),
                    "initial adapter history",
                )
        else:
            saved = publish_adapter(path, save, validate)
        if not (self.profile["host"] and saved):
            check(
                runtime.fingerprint(load_file(str(path / WEIGHT)))
                == self.behavior_version,
                "LoRA archive",
            )
        self.path, self.fp, self.step = (
            path,
            saved if self.profile["host"] and saved else sha(path / WEIGHT),
            step,
        )
        for c in self.roll:
            c.pipe.send(("sync", step, self.fp, path, None))
        acks = []
        for i, c in enumerate(self.roll):
            c.result("sync", step, self.fp)
            acks.append((i, step, version, self.fp))
        return self.fp, acks

    def bind(self, batch, pairs, items, bound):
        self.batch, self.pairs, self.bound = batch, pairs, bound
        if self.profile["host"] and self.step < self.args.through:
            self.prepared = self.executor.submit(self.prepare_batch, self.step + 1)
        immutable(self.root / f"bound-{self.step:03}.json", bound)

    def reuse(self, n, arm):
        return self.archive.lookup(n, arm, self.behavior_version)

    def siblings(self, n):
        if self.archive:
            for arm in ARMS:
                yield self.reuse(n, arm)

    def generate(self, step, adapter, missing):
        check((step, adapter) == (self.step, self.fp), "actor version")
        groups = [[] for c in self.roll]
        order = missing
        if self.profile.get("rollout_order") == "length":
            order = tm.call(
                "rollout_order",
                balance.dispatch,
                missing,
                self.batch["ids"],
                self.strata,
            )
            tm.event("rollout_priority", slots=order)
        for j in order:
            x = missing[j]
            claim = self.path / (x.key + ".claim")
            expect = dict(
                step=step,
                version=self.behavior_version,
                prompt=digest(x.prompt),
                seed=x.seed,
            )
            if claim.exists():
                check(
                    read(claim) == expect and claim.with_suffix(".json").exists(),
                    "unresolved generation",
                )
            else:
                check(
                    not claim.with_suffix(".json").exists(),
                    "unexpected existing answer",
                )
                groups[j % len(groups)].append((j, x, claim, expect))
        check(
            (not self.args.reuse_only and step != self.replay_step) or not any(groups),
            "new rollout disabled by reuse-only",
        )
        active = []
        positions = {}
        for c, group in zip(self.roll, groups, strict=True):
            if not group:
                continue
            for _, _, path, expect in group:
                write(path, expect, True)
            fsync(self.path)
            self.ledger.begin(
                "train",
                {
                    str(path.relative_to(self.root)): sha(path)
                    for _, _, path, _ in group
                },
            )
            c.pipe.send(
                ("generate", step, adapter, self.path, [(j, x) for j, x, _, _ in group])
            )
            active.append(c)
            positions[c] = [j for j, *_ in group]
        if self.profile["pipeline"]:
            pipeline.complete(active, positions, self.root, step, adapter)
        else:
            for c in active:
                c.result("generate", step, adapter)
        return {
            j: dict(
                sample=read(self.path / (x.key + ".json")),
                raw=read(self.path / (x.key + ".lp")) if self.raw else None,
                claimed=True,
            )
            for j, x in missing.items()
        }

    def prefill(self, rank, fp, requests):
        c = self.roll[rank]
        c.pipe.send(("prefill", self.step, fp, self.path, requests))
        return c.result("prefill", self.step, fp)

    def record_probabilities(self, items, delivery, lp, sources):
        files = {}
        for j, values in lp.items():
            slot = items[j]
            record = dict(
                key=slot.key,
                adapter=self.fp,
                ids=digest(delivery.answers[j]),
                prompt=digest(slot.prompt),
                lp=values,
                source=sources[j],
            )
            path = self.path / (slot.key + ".lp")
            if sources[j] == "vllm_v1_prefill":
                immutable(path, record)
            check(read(path) == record, "old probability file")
            files[slot.key] = sha(path)
        return files

    def auto_sha(self, step):
        return sha(self.root / f"auto-{step:03}.json")

    def score(self, step, items, delivery):
        for j, x in enumerate(items):
            immutable(self.path / (x.key + ".json"), delivery.evidence[j]["sample"])
        request = dict(
            step=step,
            version=self.behavior_version,
            batch=self.batch,
            keys=self.bound["keys"],
            fp=self.fp,
        )
        immutable(self.root / f"score-{step:03}.json", request)
        # The locked worker accepts baseline arm names. Its raw tags are common.
        arm = core.cfg(core.Q)["arms"]["m1"] if self.raw else self.cfg["arm"]
        if self.raw and step <= epochs.BATCHES:
            self.archive.seed(self, delivery.answers)
        pipeline.score_batch(self.root, arm, step)
        doc = read(self.root / f"graded-{step:03}.json")
        if self.raw:
            route = Routing.bind(
                self.recipe, self.pairs, delivery.answers, doc["rewards"]
            )
            doc.update(route.receipt())
            immutable(self.root / f"effective-{step:03}.json", doc)
        return doc

    def execute(self, op, parts, calc):
        s = op.state
        check(len(parts) == len(self.train) + 1, "training topology")
        if self.shared:
            residency.transition(self.roll, "sleep", self.step, self.fp)
        with tm.span("broadcast"):
            self.buffer[128].copy_(flat(op.ps))
        if self.raw:
            self.buffer[129].copy_(s.ema)
        prior = any(r["D"] for r in s.history) if self.raw else False
        for i, c in enumerate(self.train, 1):
            c.pipe.send(
                (
                    self.step,
                    s.version,
                    parts[i],
                    op.route.denominators,
                    {j: op.lp[j] for j, *_ in parts[i] if j in op.lp},
                    prior,
                    bytes(s.streams[i]),
                )
            )
        rows, current = workers.calculate(op, parts[0], s.streams[0])
        s.streams[0] = torch.tensor(list(current), dtype=torch.uint8)
        for i, c in enumerate(self.train, 1):
            n, v, answers, new = tm.call("gradient_barrier", c.receive)
            check(
                (n, v) == (self.step, s.version)
                and [r["j"] for r in answers] == [j for j, *_ in parts[i]],
                "worker binding",
            )
            rows.extend(answers)
            s.streams[i] = torch.tensor(list(new), dtype=torch.uint8)
        return rows

    def acknowledge(self, step, version, report):
        msg = (step, version, digest(report))
        for c in self.train:
            c.pipe.send(msg)
        with tm.span("gate_barrier"):
            return all(c.receive() == msg for c in self.train)

    def verify_evidence(self, n, tx):
        bound = read(self.root / f"bound-{n:03}.json")
        request = read(self.root / f"score-{n:03}.json")
        reward = read(self.root / f"graded-{n:03}.json")
        effective = read(self.root / f"effective-{n:03}.json") if self.raw else reward
        check(
            digest(bound) == tx["binding"]
            and digest(request) == tx["request"] == reward["request"]
            and reward["auto"] == self.auto_sha(n)
            and reward["rewards"] == effective["rewards"]
            and digest(effective) == tx["receipt"],
            "restored score or binding drift",
        )
        folder = self.root / "online" / f"step-{n:03}"
        check(
            all(
                k in bound["keys"] and sha(local(folder, k + ".lp")) == h
                for k, h in tx["lp_files"].items()
            ),
            "restored LP drift",
        )
        samples = [read(local(folder, k + ".json")) for k in bound["keys"]]
        from ..isdpo.inputs import slots, validate_rollout, shared_answers
        from ..orchestration.interfaces import Rollout

        batch, pairs, roster = self.prepare_batch(n)
        self.behavior_version = v = tx["before"]
        items = slots(self.cfg, pairs, n, v)
        keys = [a.key for a in items]
        from .retention import evidence_weight

        fp = evidence_weight(self.root, n - 1, bound["adapter"])
        check(
            bound
            == dict(
                step=n,
                version=v,
                adapter=fp,
                behavior=self.cfg["behavior"],
                roster=digest(roster),
                keys=keys,
            )
            and request == dict(step=n, version=v, batch=batch, keys=keys, fp=fp)
            and evidence_weight(self.root, n, tx["adapter"]) == tx["adapter"],
            "behavior or adapter binding",
        )
        shared = shared_answers(
            self.recipe,
            n,
            v,
            bound,
            items,
            self.reuse,
            siblings=self.siblings,
            first_only=self.cfg["epochs"] > 1,
        )
        answers = [r["record"]["token_ids"] for r in samples]
        check(
            sorted(shared) == tx["reused"] and digest(answers) == tx["answers"],
            "reuse or answer drift",
        )
        validate_rollout(
            items,
            Rollout(fp, answers, {j: dict(sample=s) for j, s in enumerate(samples)}),
            n,
            fp,
            shared,
        )
        auto = read(self.root / f"auto-{n:03}.json")
        check(
            auto["request"] == tx["request"]
            and len(auto["slots"]) == len(reward["rewards"]) == 128,
            "score coverage",
        )
        for j, item in enumerate(items):
            k = item.key
            claim = local(folder, k + ".claim")
            check(
                (
                    (not claim.exists())
                    if k in shared
                    else read(claim)
                    == dict(
                        step=n, version=v, prompt=digest(item.prompt), seed=item.seed
                    )
                ),
                "generation claim",
            )
            z = auto["slots"][j]
            check(
                (
                    z["key"],
                    z["output"],
                    z["ids_sha"],
                    z["budget"],
                    z["id"],
                    z["draw"],
                    z["reward"],
                    z["rule"],
                )
                == (
                    k,
                    samples[j]["sha"],
                    digest(answers[j]),
                    8192,
                    roster[j]["id"],
                    j % 8,
                    reward["rewards"][j],
                    core.cfg(core.Q)["reward"],
                ),
                "score slot",
            )
        Routing.bind(self.recipe, pairs, answers, reward["rewards"]).verify(effective)
        check(
            f"diagnostics-{n:03}.json" in tx["diagnostics"]
            and all(
                sha(local(self.root, name)) == h
                for name, h in tx["diagnostics"].items()
            ),
            "missing training diagnostics",
        )

    def diagnostics(self, op, reduced):
        import numpy as np

        _, trace, mean = reduced
        files = {}
        name = f"diagnostics-{self.step:03}"
        if trace is not None:
            import io

            buf = io.BytesIO()
            np.save(buf, trace, allow_pickle=False)
            payload = buf.getvalue()
            path = self.root / (name + ".npy")
            if not path.exists():
                with tempfile.NamedTemporaryFile(dir=self.root) as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                    os.link(f.name, path)
            check(sha(path) == digest(payload), "conflicting position trace")
            files[path.name] = sha(path)
        data = dict(
            rows=op.rows, entropy_mean=mean, positions=files.copy(), sources=op.sources
        )
        if op.policy.ema:
            data.update(
                ema_distance_student=(op.state.ema - flat(op.ps))
                .double()
                .norm()
                .item(),
                ema_distance_initial=(op.state.ema.cpu() - self.initial)
                .double()
                .norm()
                .item(),
                initial_power=(1 - op.cfg["ema_new"]) ** op.state.updates,
            )
        dest = self.root / (name + ".json")
        immutable(dest, data)
        fsync(self.root)
        files[dest.name] = sha(dest)
        return files

    def backup(self, manifest):
        self.last = manifest
        doc = tm.call(
            "mirror",
            replicate,
            self.root,
            self.args.backup,
            manifest,
            scope=self.args.scope,
        )
        if self.ledger and (
            self.ledger.state["pending"] is None
            or manifest["generation"] > self.ledger.state["batch"]
        ):
            self.ledger.signed(doc, "train")

    def seal(self, model):
        return seal(model, self.path)

    def evaluate(self, model):
        """Check the committed handoff only. Evaluation is a separate command."""
        immutable(
            self.root / "handoff.json",
            dict(model=digest(model), head=self.last["head"]),
        )

    def finish(self):
        arm = core.cfg(core.Q)["arms"]["m1"] if self.raw else self.cfg["arm"]
        pipeline.diagnostics(self.root, arm, self.last["generation"])
        self.backup(self.last)


def epoch_model(folder, plan, record):
    """An independently verifiable LoRA plus its committed step, without Adam state."""
    from .evaluation import handoff
    from types import SimpleNamespace
    from . import retention

    ident, step = record["identity"], record["cursor"]
    check(
        ident["backend_identity"] == "unified_cuda/1"
        and retention.epoch_export(ident, step)
        and record["transaction"] == digest(record["evidence"])
        and record["version"] == record["evidence"]["after"],
        "epoch commit",
    )
    state = SimpleNamespace(
        cursor=step, updates=record["updates"], version=record["version"]
    )
    model = handoff(
        plan, ident, state, digest(record), ident["runtime"]["suite"], epoch_end=True
    )
    model = seal(model, folder)
    check(model["files"][WEIGHT] == record["evidence"]["adapter"], "epoch adapter")
    return model | dict(source="unified_epoch", adapter_path=".", commit=record)


def export_epoch(root, plan, ident, step):
    from . import retention

    if ident["backend_identity"] != "unified_cuda/1" or not retention.epoch_export(
        ident, step
    ):
        return
    rec = read(local(root, f"step-{step:03}/commit.json"))
    check(rec["cursor"] == step and rec["identity"] == ident, "epoch identity")
    folder = local(root, epochs.model_dir(step))
    immutable(local(folder, "model.json"), epoch_model(folder, plan, rec))
    fsync(folder)


def seal(model, path):
    check_adapter(path, base=model["base"], fixed=True)
    files = {k: sha(path / k) for k in (WEIGHT, CONFIG)}
    wid = digest(dict(base=model["base"], adapter=files))
    return model | dict(
        source="unified_cuda",
        files=files,
        weight_id=wid,
        adapter_path=epochs.model_dir(model["steps"]),
        generation_namespace=digest(
            [wid, model["engine"], model["tokenizer"], model["template"]]
        ),
    )
