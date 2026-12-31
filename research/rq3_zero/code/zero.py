"""Zero v2. No entrypoint starts a training run."""

from tools import *
import f4, objective as op, legacy, telemetry
from probe_kv import cached
from portable import checked, load as strict_load

HERE = Path(__file__).resolve().parent
SPEC = {
    "F0": ("solution", "unit", None),
    "F1": ("dag", "unit", None),
    "F2": ("frontier", "unit", None),
    "F3": ("frontier", "probe", None),
    "F4": ("frontier", "restore", None),
    "F3-Clip": ("frontier", "probe", 0.06),
}


def expected(arm):
    check(arm in SPEC, "unknown arm")
    prompt, weight, cap = SPEC[arm]
    return dict(
        arm=arm,
        version=2,
        prompt=prompt,
        weight=weight,
        term_cap=cap,
        clip_norm=0.1,
        status="candidate",
    )


def parse(obj):
    check(
        type(obj) is dict
        and "term_cap" in obj
        and js(obj) == js(expected(obj.get("arm"))),
        "invalid/missing v2 arm, cap or override",
    )
    return obj.copy()


def terms(z, t, cfg):
    cap = parse(cfg)["term_cap"]
    check(
        z.shape == t.shape and z.ndim == 2 and z.shape[1] >= 128 and z.shape[0] > 0,
        "loss shape",
    )
    return op.finite(bounded_kl(op.finite(z), op.finite(t), True, k=128, cap=cap))


def backend(engine):
    check(engine in ("reference", "kv"), "unknown probe engine")
    return cached if engine == "kv" else op.decode


class CostProbe(f4.Probe):
    def timed(self, method, key, net, *args):
        if not next(net.parameters()).is_cuda:
            return method(net, *args)
        torch.cuda.synchronize()
        start = time.monotonic()
        method(net, *args)
        torch.cuda.synchronize()
        args[-1][key] += time.monotonic() - start

    def decode(self, net, *args):
        return self.timed(super().decode, "teacher_probe_s", net, *args)

    def score(self, net, *args):
        return self.timed(super().score, "student_probe_s", net, *args)


def prepare(
    net, row, chunk, batch_size, cfg, observed=None, *, probe_engine="reference"
):
    check(row["arm"] == cfg["arm"], "arm mismatch")
    decoder = backend(probe_engine)
    if cfg["weight"] == "unit":
        return op.prepare(net, row, chunk, batch_size)
    # One probe pass also measures the shadow on both weighting policies.
    r = dict(row, arm="F4")
    probe = CostProbe(r, chunk, decoder=decoder)
    start = time.perf_counter()
    t, w4, stats = probe.prepare(net, r, chunk, batch_size)
    if next(net.parameters()).is_cuda:
        torch.cuda.synchronize()
    if observed is not None:
        observed.append(probe)
    if probe_engine == "kv":
        check(
            stats["kv_prefills"]
            == stats["positive"] + stats["negative"] - stats["empty_anchor_eos"]
            and stats["kv_incremental"] + stats["kv_prefills"] == stats["decoded"],
            "incomplete KV coverage",
        )
    stats["probe_pipeline_calls"] = 1
    if next(net.parameters()).is_cuda:
        stats["probe_pipeline_s"] = time.perf_counter() - start
    stats["w4_effective"] = stats["effective"]
    if cfg["weight"] == "probe":
        stats["weight_sum"] = stats["shadow_weight_sum"]
        stats["effective"] = stats["shadow_effective"]
        for k in list(stats):
            if k.startswith("weight_bin_"):
                del stats[k]
        for k in list(stats):
            if k.startswith("shadow_weight_bin_"):
                stats[k[7:]] = stats[k]
        w = probe.w3
    else:
        w = w4
    stats["applied_restored_base"] = (
        stats["restored_base"] if cfg["weight"] == "restore" else 0.0
    )
    stats["triggered_response"] = int(bool(stats["positive"] + stats["negative"]))
    stats["candidate_response"] = int(bool(stats["B"]))
    return t, w, stats


def backward(net, row, chunk, cfg, *, fault=False, probe_engine="reference"):
    cfg = parse(cfg)
    check(
        row["arm"] == cfg["arm"]
        and len(row["y"]) == len(row["mask"])
        and row["N"] == sum(row["mask"]) > 0
        and chunk > 0,
        "input",
    )
    observed = []

    def pre(net, r, c, b):
        return prepare(net, r, c, b, cfg, observed, probe_engine=probe_engine)

    def objective(z, t):
        ell = terms(z, t, cfg)
        if observed:
            probe = observed[0]
            ids = probe.blocks[probe.j]
            probe.j += 1
            with torch.no_grad():
                # Log shadow differences on the training logits, without another forward.
                raw = (
                    ell.detach()
                    if cfg["term_cap"] is None
                    else bounded_kl(z.detach(), t, True, k=128, cap=None)
                )
                probe.stats["same_state_raw_loss_F4_minus_F3"] += float(
                    ((probe.w4[ids] - probe.w3[ids]) * raw).sum()
                ) / (16 * row["N"])
        return ell

    return f4.bind(op.backward, prepare=pre, terms=objective)(
        net, row, chunk, fault=fault
    )


class Plan:
    def __init__(self, root, *, probe_engine="reference"):
        backend(probe_engine)
        self.probe_engine = probe_engine
        self.root = root
        info = strict_load(HERE / "protocol.json")
        checked(root / "plan.json", info["data"])
        self.lock = strict_load(root / "plan.json")
        self.info = info
        self.arms = {k: parse(v) for k, v in info["arms"].items()}
        check(
            self.arms == {a: expected(a) for a in ARMS}
            and self.lock["config"]["clip_norm"] == 0.1
            and "cap" not in self.lock["config"],
            "arm manifest",
        )
        check(info["rule"] == f4.RULE and self.lock["version"] == 2, "policy drift")
        self.id = sha(HERE / "protocol.json")

    def rows(self, step):
        check(1 <= step <= 92, "bad step")
        rows = []
        seen = set()
        for q in self.lock["batches"][step - 1]:
            file = self.root / "inputs" / q
            checked(file, self.lock["files"][q])
            obj = strict_load(file)
            check(obj["qid"] == q, "packet")
            scoped(obj["rows"], seen)
            for r in obj["rows"]:
                check_row(r)
                rows.append(
                    dict(
                        r,
                        qid=q,
                        x=obj["x"],
                        rank=len(rows) % 4,
                        options=dict(
                            solution=obj["h"],
                            dag=obj["pi"][obj["all"]],
                            frontier=obj["pi"][r["pi"]],
                        ),
                    )
                )
        return rows


class Data:
    synthetic = False
    validated_real = True

    def __init__(self, plan, arm):
        self.plan = plan
        self.arm = arm
        self.spec = parse(plan.arms[arm])
        self.probe_engine = (
            plan.probe_engine if self.spec["weight"] != "unit" else "reference"
        )
        self.lock = plan.lock
        self.cfg = dict(self.lock["config"], **self.spec)
        self.pin = dig([plan.id, self.cfg])

    def batch(self, step, rows=None):
        check(
            self.cfg == dict(self.lock["config"], **parse(self.spec))
            and self.pin == dig([self.plan.id, self.cfg]),
            "policy changed",
        )
        batch = []
        for record in (self.plan.rows(step) if rows is None else rows):
            r = dict(record)
            r["u"] = r.pop("options")[self.spec["prompt"]]
            r["arm"] = self.arm
            check(
                max(len(r["x"]), len(r["u"]))
                + len(r["y"])
                + 7 * (self.spec["weight"] != "unit")
                <= self.lock["limit"],
                "capacity",
            )
            batch.append(r)
        return batch


class Engine(legacy.ZeroTrainer):
    def __init__(self, data, net, store, *, fault=None, team=None):
        if team is not None:
            check(team.net is net and team.ready and fault is None, "replica ownership")
            self.team = team
        self.spec = parse(data.spec)
        self.probe_engine = getattr(data, "probe_engine", "reference")
        backend(self.probe_engine)
        check(
            self.spec["weight"] != "unit" or self.probe_engine == "reference",
            "unit arms never run KV",
        )
        check(
            self.spec["arm"] == data.arm
            and data.cfg["clip_norm"] == 0.1
            and all(data.cfg[k] == v for k, v in self.spec.items()),
            "config binding",
        )
        if not data.synthetic:
            import runtime

            check(
                type(data) is Data
                and runtime.fingerprint(runtime.adapter(net)) == data.cfg["initial"],
                "B0 identity",
            )
        super().__init__(data, net, store, fault=fault)
        if team is not None:
            self.ident.update(
                logical_ranks=4, num_gpus=team.count, placement="length-minimax-v1"
            )
        self.ident.update(
            term_cap=self.spec["term_cap"],
            policy=dig(self.spec),
            clip_norm=0.1,
            probe_engine=self.probe_engine,
        )

    def batch(self, previous):
        triggered = set()
        cand = set()

        def dispatch(net, row, chunk, *, fault):
            st = backward(
                net, row, chunk, self.spec, fault=fault, probe_engine=self.probe_engine
            )
            if st["triggered_response"]:
                triggered.add(row["qid"])
            if st["candidate_response"]:
                cand.add(row["qid"])
            return st

        check(
            parse(self.spec) == self.data.spec
            and self.ident["policy"] == dig(self.spec)
            and self.ident["probe_engine"]
            == self.probe_engine
            == getattr(self.data, "probe_engine", "reference")
            and self.cfg["clip_norm"] == 0.1,
            "policy mismatch",
        )
        ans = f4.bind(legacy.ZeroTrainer.batch, backward=dispatch)(self, previous)
        team = getattr(self, "team", None)
        if team is not None:
            triggered.update(team.triggered)
            cand.update(team.candidates)
        h = self.state.history[-1]
        h.update(
            triggered_questions=len(triggered),
            candidate_questions=len(cand),
            pre_clip_norm=h["clip"],
            clipped=int(h["clip"] > 0.1),
            updates=self.state.updates,
        )
        h["clip_frequency"] = sum(x["clipped"] for x in self.state.history) / len(
            self.state.history
        )
        telemetry.event(
            "zero_update", arm=self.data.arm, probe_engine=self.probe_engine, **h
        )
        return ans
