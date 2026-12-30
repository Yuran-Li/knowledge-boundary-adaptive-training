"""Unified state. Only a sealed transaction of the same backend can resume."""

from dataclasses import dataclass, field
from pathlib import Path
import json, os, random, tempfile, fcntl, shutil
import numpy as np
import torch
from . import retention
from ..common import check, sha, read, digest, js
from .epochs import schedule, total
from ..isdpo.objective import flat, fingerprint
from ..orchestration.state import checksum

BACKEND = "unified_cpu/1"


def identity(run, plan, source, runtime):
    backend = "unified_cuda/1" if runtime.get("adapter") == "peft-vllm" else BACKEND
    c = plan["recipe"]
    check(bool(run and source and runtime), "run identity")
    return dict(
        schema=1,
        run_id=run,
        method_id=c["method_id"],
        method=plan["method"],
        research_identity=plan["scientific_id"],
        backend_identity=backend,
        source_backend=backend,
        target_backend=backend,
        source=source,
        runtime_identity=digest(runtime),
        runtime=runtime,
        model_identity=digest(
            [
                plan["model_config"]["base"],
                plan["tokenizer"],
                plan["template"],
                c["initial"],
            ]
        ),
        dataset_identity=digest([c["dataset"], c["manifest_sha"], plan["order"]]),
        plan=digest(plan),
    )


def parameters(net):
    return [p for p in net.parameters() if p.requires_grad]


def logical_width(runtime):
    if "hybrid" in runtime:
        check(
            runtime["hybrid"] == "resident-kv-v1"
            and runtime["train"] == runtime["rollout"] == runtime["logical"] == 8
            and runtime["placement"] == "weighted",
            "invalid hybrid topology",
        )
        return 8
    check(runtime.get("logical", 4) == 4, "legacy topology")
    return 4


def cpu_streams(width=4):
    return [torch.Generator().manual_seed(42 + i).get_state() for i in range(width)]


@dataclass
class State:
    version: str
    ema: torch.Tensor | None
    updates: int = 0
    history: list = field(default_factory=list)
    streams: list = field(default_factory=cpu_streams)

    @property
    def cursor(self):
        return len(self.history)

    @classmethod
    def start(cls, net, sd, streams=None):
        vec = flat(parameters(net))
        return cls(
            fingerprint(vec),
            vec.clone() if sd else None,
            streams=cpu_streams() if streams is None else streams,
        )

    def capture(self, net, opt, cfg, identity, transaction):
        check(len(self.streams) == logical_width(identity["runtime"]), "rank RNG count")
        npstate = np.random.get_state()
        check(self.version == fingerprint(flat(parameters(net))), "student changed")
        return dict(
            identity=identity,
            consumed_batches=self.cursor,
            cursor=self.cursor,
            optimizer_updates=self.updates,
            scheduler=schedule(cfg, self.updates),
            version=self.version,
            student={
                k: p.detach().cpu()
                for k, p in net.named_parameters()
                if p.requires_grad
            },
            optimizer=opt.state_dict(),
            ema=self.ema,
            history=json.loads(js(json.loads(js(self.history)))),
            lora_generation=self.cursor + 1,
            recovery_generation=self.cursor,
            rng=dict(
                cpu=torch.get_rng_state(),
                python=random.getstate(),
                numpy=(npstate[0], npstate[1].tolist(), *npstate[2:]),
                logical=self.streams,
            ),
            transaction=transaction,
        )

    @staticmethod
    def validate(pkt, cfg, sd):
        n, u = pkt["cursor"], pkt["optimizer_updates"]
        check(
            0 < n <= cfg["steps"] == total(pkt["identity"])
            and n
            == pkt["consumed_batches"]
            == pkt["recovery_generation"]
            == len(pkt["history"])
            == pkt["lora_generation"] - 1,
            "generation",
        )
        check(
            u == sum(bool(v["N"]) for v in pkt["history"])
            and pkt["scheduler"] == schedule(cfg, u),
            "updates",
        )
        check(
            pkt["optimizer"]["param_groups"][0]["lr"] == schedule(cfg, u)["lr"],
            "learning rate",
        )
        moments = pkt["optimizer"]["state"]
        check(
            len(moments) == (len(pkt["student"]) if u else 0)
            and all(x["step"].item() == u for x in moments.values()),
            "moments",
        )
        vec = torch.cat([pkt["student"][k].flatten() for k in pkt["student"]])
        check(
            fingerprint(vec) == pkt["version"] and torch.isfinite(vec).all(), "student"
        )
        e = pkt["ema"]
        check(
            (e is not None) == sd
            and (
                not sd
                or e.shape == vec.shape
                and torch.isfinite(e).all()
                and not e.requires_grad
            ),
            "EMA",
        )
        rng = pkt["rng"]
        check(
            len(rng["logical"]) == logical_width(pkt["identity"]["runtime"]),
            "logical RNG",
        )
        check(
            all(
                isinstance(t, torch.Tensor)
                and t.dtype == torch.uint8
                and t.ndim == 1
                and t.numel() > 0
                for t in [rng["cpu"], *rng["logical"]]
            ),
            "RNG format",
        )
        if u:
            for i, student in enumerate(pkt["student"].values()):
                for field in ("exp_avg", "exp_avg_sq"):
                    val = moments[i][field]
                    check(
                        val.shape == student.shape
                        and val.dtype == student.dtype
                        and torch.isfinite(val).all(),
                        "optimizer slot",
                    )
        return n, u, e, rng

    @classmethod
    def restore(cls, pkt, expected, net, opt, cfg, sd):
        check(
            pkt["identity"] == expected
            and expected["source_backend"]
            == expected["target_backend"]
            == expected["backend_identity"]
            == ("unified_cuda/1" if parameters(net)[0].is_cuda else BACKEND),
            "backend or identity",
        )
        n, u, e, rng = cls.validate(pkt, cfg, sd)
        names = {k: p for k, p in net.named_parameters() if p.requires_grad}
        check(list(names) == list(pkt["student"]), "LoRA keys")
        with torch.no_grad():
            for k, p in names.items():
                v = pkt["student"][k]
                check(p.shape == v.shape and p.dtype == v.dtype, "LoRA layout")
                p.copy_(v)
        if sd:
            e = e.to(parameters(net)[0].device)
        opt.load_state_dict(pkt["optimizer"])
        torch.set_rng_state(rng["cpu"])
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        return cls(pkt["version"], e, u, pkt["history"], rng["logical"])


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, data):
    if path.exists() and read(path) == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(js(data).encode())
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
            sync(path.parent)
        finally:
            temp.unlink(missing_ok=True)


class Journal:
    """Single writer. A directory rename publishes weights and scientific receipt together."""

    def __init__(self, root, ident):
        self.root = Path(root)
        self.ident = ident
        self.parent = None
        self.n = 0
        self.replay = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        check(self.root.resolve() == self.root.absolute(), "indirect store")
        self.lock = (self.root / ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, *args):
        self.lock.close()

    def commit(self, pkt):
        n = pkt["cursor"]
        check(
            n == self.n + 1 and pkt["identity"] == self.ident,
            "noncontiguous transaction",
        )
        d = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.root))
        try:
            path = d / "state.pt"
            torch.save(pkt, path)
            sync(path)
            rec = dict(
                identity=self.ident,
                cursor=n,
                parent=self.parent,
                sha=sha(path),
                version=pkt["version"],
                transaction=digest(pkt["transaction"]),
                evidence=pkt["transaction"],
                state=checksum(pkt),
            )
            if self.ident.get("runtime", {}).get("epochs", 1) > 1:
                rec["updates"] = pkt["optimizer_updates"]
            if self.replay:
                self.verify_replay(rec)
            publish(d / "commit.json", rec)
            os.rename(d, self.root / f"step-{n:03}")
        finally:
            if d.exists():
                shutil.rmtree(d)
        sync(self.root)
        self.n, self.parent = n, digest(rec)
        self.replay = None

    def verify_replay(self, rec):
        # torch.save container bytes may differ across writers. All typed
        # fields, evidence and the parent hash must be identical.
        check(rec == self.replay["record"] | dict(sha=rec["sha"]), "replay state drift")

    def export(self):
        # Publish only immutable local files; no remote receipt is inferred.
        manifest = dict(
            identity=self.ident,
            generation=self.n,
            head=self.parent,
            objects=[
                f"step-{i:03}/{k}"
                for i in range(1, self.n + 1)
                for k in ("commit.json", "state.pt")
            ],
        )
        retention.describe(self.root, manifest)
        if self.replay:
            manifest["replay"] = self.replay
        publish(self.root / "recovery.json", manifest)
        return manifest

    def load(self, resume, verify=None):
        dirs = sorted(self.root.glob("step-*"), key=lambda p: int(p.name[5:]))
        check(len(dirs) <= total(self.ident), "checkpoint beyond plan")
        check(bool(dirs) == resume, "explicit resume or new directory required")
        if not dirs:
            check(not (self.root / "recovery.json").exists(), "missing checkpoint")
            return None
        head = self.root / "recovery.json"
        last = read(head) if head.exists() else None
        if last:
            check(
                last["identity"] == self.ident and 0 < last["generation"] <= len(dirs),
                "rollback or foreign recovery",
            )
            check(last["objects"] == retention.objects(last), "checkpoint coverage")
            self.replay = last.get("replay")
            if self.replay is not None:
                r = self.replay["record"]
                check(
                    digest(r) == self.replay["head"]
                    and r["identity"] == self.ident
                    and r["cursor"] == last["generation"] + 1 <= total(self.ident)
                    and r["parent"] == last["head"]
                    and digest(r["evidence"]) == r["transaction"],
                    "replay binding",
                )
        for n, d in enumerate(dirs, 1):
            path = d / "state.pt"
            required = (
                not last
                or n >= last["generation"]
                or retention.keep(last, retention.state(n))
            )
            present = path.exists()
            check(
                not path.is_symlink() and (present or not required),
                "missing active checkpoint",
            )
            check(
                d.name == f"step-{n:03}"
                and all(
                    f.is_file() and not f.is_symlink()
                    for f in ([path] if present else []) + [d / "commit.json"]
                )
                and not d.is_symlink(),
                "checkpoint files",
            )
            rec = read(d / "commit.json")
            check(
                rec["identity"] == self.ident
                and rec["cursor"] == n
                and rec["parent"] == self.parent
                and (sha(path) == rec["sha"] if present else len(rec["sha"]) == 64),
                "chain",
            )
            check(digest(rec["evidence"]) == rec["transaction"], "transaction digest")
            if self.replay and n == self.replay["record"]["cursor"]:
                self.verify_replay(rec)
                self.replay = None
            if verify:
                verify(n, rec["evidence"])
            self.n, self.parent = n, digest(rec)
            if last and last["generation"] == n:
                check(last["head"] == self.parent, "recovery mismatch")
        if self.replay and verify:
            verify(n + 1, self.replay["record"]["evidence"])
        # A long-lived resumed trainer must not pin a retired recovery point in
        # /proc/maps. Preserve the reader guard and the low-RAM audit path.
        eager = (
            verify is not None
            and retention.sparse(self.ident)
            and self.ident["runtime"].get("epochs", 1) > 1
        )
        pkt = torch.load(path, map_location="cpu", weights_only=True, mmap=not eager)
        check(
            pkt["identity"] == self.ident
            and pkt["cursor"] == n
            and pkt["version"] == rec["version"]
            and ("updates" not in rec or rec["updates"] == pkt["optimizer_updates"])
            and digest(pkt["transaction"]) == rec["transaction"]
            and checksum(pkt) == rec["state"],
            "checkpoint",
        )
        return pkt
