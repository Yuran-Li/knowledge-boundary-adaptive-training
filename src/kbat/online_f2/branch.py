"""Only transform a verified B/1 route, after generation and scoring."""

from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite

from ..common import check, digest
from ..science.recipes import Recipe
from .judge import Pending
from .knowledge import matched

MODES = (
    "skip",
    "full_solution",
    "full_dag",
    "shared_matched",
    "shared_static",
    "adaptive_f2",
)
DYNAMIC = {"shared_matched", "adaptive_f2"}


@dataclass(frozen=True)
class Config:
    mode: str
    epochs: int
    lr: float
    decay_steps: int
    coefficient: float = 1.0
    normalization: str = "native_joint"
    hybrid: bool = False

    def __post_init__(self):
        check(self.mode in MODES and self.epochs in (1, 2), "online method")
        check(
            type(self.decay_steps) is int
            and self.decay_steps >= 64 * self.epochs
            and 0 < self.lr
            and isfinite(self.lr),
            "positive linear schedule",
        )
        check(
            type(self.hybrid) is bool
            and self.normalization in ("native_joint", "separate", "preserve_grpo")
            and self.coefficient > 0
            and isfinite(self.coefficient),
            "loss policy",
        )

    @property
    def parent(self):
        return "grpo" if self.mode == "skip" else "m1-f"


class Branch:
    def __init__(self, config, bank, prompts, store=None):
        self.config = config
        self.bank = bank
        self.prompts = prompts
        self.store = store
        check((store is not None) == (config.mode in DYNAMIC), "judge requirement")
        check(all(q == g.qid for q, g in bank.items()), "bank identity")
        self.spec = dict(
            **vars(config),
            graphs=digest({q: g.signature for q, g in bank.items()}),
            judge=store.judge.identity() if store else None,
            template=digest(prompts.wrapper),
            zero_loss="F2-top128-forward-no-cap-v1",
            static="roots",
            matched="four-normalized-l1-v1",
        )

    def configure(self, plan, profile):
        c = self.config
        cfg = plan["recipe"]
        check(
            plan["method"] == c.parent
            and cfg["epochs"] == c.epochs
            and cfg["wrapper"] == self.prompts.wrapper,
            "wrong parent",
        )
        check(
            bool(profile.get("hybrid")) == c.hybrid and plan["model"] == "qwen3-4b",
            "runtime",
        )
        check(
            (cfg["loss_k"], cfg["clip_norm"], cfg["batch"], cfg["temperature"])
            == (128, 0.1, 16, 1),
            "parent objective",
        )
        if (
            c.mode not in ("skip", "full_solution")
            and profile.get("adapter") != "synthetic-v1"
        ):
            from ..baseline.loader import dataset

            rows = dataset(cfg)[0]
            check(
                len(self.bank) == 1024
                and all(
                    row["id"] in self.bank
                    and self.bank[row["id"]].question == row["problem"]
                    and self.bank[row["id"]].solution_sha
                    == digest(row["verified_solution"].encode())
                    for row in rows
                ),
                "incomplete training bank",
            )
        p = derive(plan, self.spec)
        return Recipe.resolve(p), p

    def select(self, g, ys, keys, epoch, step):
        check(
            len(ys) == len(keys) == len(set(keys)) == 8 and all(ys),
            "eight actual responses",
        )
        mode = self.config.mode
        details = [{} for _ in ys]
        if mode in DYNAMIC:
            sets = []
            pending = []
            for i, (y, key) in enumerate(zip(ys, keys)):
                try:
                    labels, uid = self.store.ask(
                        g, y, epoch=epoch, step=step, slot=i, key=key
                    )
                except Pending as exc:
                    pending.append(str(exc))
                    continue
                r, f = g.reveal(labels)
                sets.append(r | f)
                details[i] = dict(
                    judge_key=uid, labels=labels, reached=sorted(r), frontier=sorted(f)
                )
            if pending:
                raise Pending(" | ".join(pending))
            if mode == "shared_matched":
                sets = [matched(g, sets, list(map(len, ys)), self.prompts)] * 8
        else:
            check(mode in ("full_dag", "shared_static"), "unexpected DAG")
            sets = [g.static() if mode == "shared_static" else frozenset(g.order)] * 8
        out = []
        for i, s in enumerate(sets):
            h, n = self.prompts.get(g, s)
            out.append(
                (
                    h,
                    dict(
                        **details[i],
                        visible=sorted(s),
                        knowledge_tokens=n,
                        graph=g.signature,
                    ),
                )
            )
        return out

    def transform(self, batch, route, keys, answers, cfg):
        step = batch["step"]
        epoch = (step - 1) // 64 + 1
        ids = batch["ids"]
        c = self.config
        check(
            len(set(ids)) == len(route.plans) == 16
            and len(answers) == len(set(keys)) == 128
            and batch.get("epoch", epoch) == epoch <= c.epochs,
            "batch mapping",
        )
        wait_record = None
        if hasattr(self.store, "prepare"):
            wait_record = self.store.prepare(batch, route, keys, answers, self.bank)
        counts = Counter(p.action for p in route.plans)
        jobs = []
        den = dict(route.denominators)
        audit = [
            dict(id=q, epoch=epoch, step=step, action=p.action, slots=[])
            for q, p in zip(ids, route.plans)
        ]
        selected = {}
        bound = {j: x for j, x, h, y, w in route.jobs}
        pending = []
        for i, p in enumerate(route.plans):
            if p.action != "OPSD" or c.mode == "full_solution":
                continue
            q = ids[i]
            check(q in self.bank, "missing DAG " + q)
            expected = self.prompts.encode(self.bank[q].question)
            check(
                all(bound.get(i * 8 + j) == expected for j in range(8)), "wrong problem"
            )
            sub = slice(i * 8, i * 8 + 8)
            try:
                selected[i] = self.select(
                    self.bank[q], answers[sub], keys[sub], epoch, step
                )
            except Pending as exc:
                pending.append(str(exc))
        if pending:
            raise Pending(" | ".join(pending))
        for j, x, h, y, w in route.jobs:
            i, d = divmod(j, 8)
            q = ids[i]
            action = route.plans[i].action
            check(y == answers[j], "off-policy assignment")
            if action == "OPSD":
                check(w == "forward" and c.mode != "skip", "direction")
                info = {}
                if c.mode != "full_solution":
                    h, info = selected[i][d]
                check(
                    len(h) <= cfg["teacher_limit"]
                    and len(h) + len(y) <= cfg["forward_capacity"],
                    "teacher overflow",
                )
                w = {"online_forward": c.coefficient}
                audit[i]["slots"].append(
                    dict(
                        **info,
                        key=keys[j],
                        draw=d,
                        response=digest(y),
                        N=len(y),
                        teacher=digest(h),
                        input_tokens=len(h),
                    )
                )
            else:
                check(action == "GRPO" and h == x, "mixed leak")
            if c.normalization == "separate" or (
                c.normalization == "preserve_grpo" and action == "GRPO"
            ):
                den[j] = counts[action] * sum(route.plans[i].mask)
            jobs.append((j, x, h, y, w))
        return replace(route, jobs=jobs, denominators=den), dict(
            questions=audit,
            denominators=sorted(den.items()),
            mode=c.mode,
            **({"judge": wait_record} if wait_record is not None else {}),
        )


def derive(plan, spec):
    """Reconstruct scientific identity for a sealed Student, without Judge access."""
    c = Config(**{k: spec[k] for k in Config.__dataclass_fields__})
    cfg = plan["recipe"]
    check(
        plan["method"] == c.parent
        and cfg["epochs"] == c.epochs
        and spec["template"] == digest(cfg["wrapper"]),
        "parent identity",
    )
    cfg = dict(
        cfg,
        method_id="online-f2/" + c.mode + "-" + digest(spec)[:16],
        online_f2=spec,
        cap=None,
        lr=c.lr,
    )
    components = dict(plan["components"])
    if c.mode not in ("skip", "full_solution"):
        components["teacher"] = "B0+" + c.mode
    return dict(
        plan,
        components=components,
        recipe=cfg,
        scientific_id=digest(
            [
                plan["model"],
                c.parent,
                cfg,
                plan["guard"],
                plan["components"]["mixed"],
                plan["order"],
            ]
        ),
    )


def attach(args, config, *, manifest=None, graph_root=None, store=None):
    """Opt in before calling unified.launch.plan/train. No global flag or new trainer."""
    from research.scientific_config import resolve

    from ..baseline import core, loader
    from .knowledge import Prompts, load_bank

    check(
        args.method == config.parent
        and args.epochs == config.epochs
        and args.hybrid == config.hybrid,
        "run config",
    )
    _, p = resolve(
        args.method, platform=args.platform, suite=args.suite, epochs=args.epochs
    )
    c = p["recipe"]
    bank = {}
    if config.mode not in ("skip", "full_solution"):
        check(manifest is not None, "DAG manifest required")
        bank = load_bank(loader.dataset(c)[0], manifest, graph_root=graph_root)
    args.online_f2 = Branch(
        config, bank, Prompts(core.tokenizer(core.Q), c["wrapper"]), store
    )
    return args


def from_file(args, path):
    from pathlib import Path

    from ..baseline import core
    from ..common import read
    from .judge import INSTRUCTIONS, Inbox, Judge, Store

    doc = read(path)
    check(
        doc.keys()
        <= {
            "config",
            "manifest",
            "graph_root",
            "exchange",
            "judge_version",
            "protocol",
            "live_bank_sha256",
        },
        "unknown online configuration",
    )
    c = Config(**doc["config"])
    store = None
    if c.mode in DYNAMIC:
        root = Path(doc["exchange"])
        check(root.is_absolute() and root.resolve() == root, "exchange path")
        model = Judge(
            doc["judge_version"],
            doc["protocol"],
            digest(INSTRUCTIONS.encode()),
            Inbox(root, core.tokenizer(core.Q)),
        )
        if "live_bank_sha256" in doc:
            from ..common import sha
            from .live import Live, judge_id

            check(
                c == Config("adaptive_f2", 1, 5e-6, 64, 1.0, "preserve_grpo", True)
                and model.identity() == judge_id()
                and sha(Path(doc["manifest"])) == doc["live_bank_sha256"]
                and args.run
                and Path(args.run).name == args.run
                and args.run not in (".", ".."),
                "frozen live F2 identity",
            )
            store = Live(root, args.run, doc["live_bank_sha256"], args)
        else:
            store = Store(root / "cache", model)
    return attach(
        args,
        c,
        manifest=Path(doc["manifest"]) if "manifest" in doc else None,
        graph_root=Path(doc["graph_root"]) if "graph_root" in doc else None,
        store=store,
    )
