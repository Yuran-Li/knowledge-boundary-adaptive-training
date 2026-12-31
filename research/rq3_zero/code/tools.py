import json, hashlib, math, os, time, random, tempfile, fcntl, shutil
from collections import Counter
from contextlib import contextmanager
from torch.nn import functional as F
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np
import torch


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_bytes())


def js(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else js(x).encode()).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


dig = digest
load = read


def aligned(h, p, k):
    assert k > 0 and p > 0 and h.ndim == 2 and len(h) == p + k
    return h[p - 1 : p + k - 1]


def hidden(model, x, y):
    h = (
        model.get_base_model()
        .model(
            input_ids=torch.tensor([x + y], device=next(model.parameters()).device),
            use_cache=False,
        )
        .last_hidden_state
    )
    return aligned(h[0], len(x), len(y))


def unpack(flat, params):
    pieces = flat.split([p.numel() for p in params])
    return [v.view_as(p) for v, p in zip(pieces, params, strict=True)]


def aggregate(grads, params):
    total = grads[0].to(params[0].device, copy=True)
    for i in range(1, len(grads)):
        total.add_(grads[i].to(total.device))
    for p, g in zip(params, unpack(total, params), strict=True):
        p.grad = g


def flat(params):
    return torch.cat([p.detach().flatten() for p in params])


def fingerprint(vector):
    return digest(vector.detach().cpu().numpy().tobytes())


@contextmanager
def isolated(net):
    modes = [(m, m.training) for m in net.modules()]
    flags = [(p, p.requires_grad) for p in net.parameters()]
    param = next(net.parameters())
    rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(
            devices=[param.device.index] if param.is_cuda else []
        ):
            yield
    finally:
        for m, mode in modes:
            m.training = mode
        for p, flag in flags:
            if p.requires_grad != flag:
                p.requires_grad_(flag)
        random.setstate(rng[0])
        np.random.set_state(rng[1])


def bounded_kl(student, teacher, forward, k=128, cap=0.06, stats=None):
    """Signed contributions on the frozen teacher support."""
    t, idx = teacher.detach().float().topk(k, dim=-1)
    s = student.gather(-1, idx).float()
    a = F.log_softmax(s, dim=-1)
    b = F.log_softmax(t, dim=-1)
    raw = b.exp() * (b - a) if forward else a.exp() * (a - b)
    clipped = raw if cap is None else raw.clamp_max(cap)
    if stats is not None:
        with torch.no_grad():
            hit = raw > clipped
            mass = (s.logsumexp(-1) - student.float().logsumexp(-1)).exp()
            stats.append(
                torch.stack(
                    (
                        raw.sum(),
                        hit.sum(),
                        hit.any(-1).sum(),
                        mass.sum(),
                    )
                    + (
                        (
                            (a.exp() * (a - b)).sum(),
                            raw.clamp_min(0).sum(),
                            raw.clamp_max(0).sum(),
                            (raw - clipped).sum(),
                        )
                        if forward
                        else ()
                    )
                )
            )
    return clipped.sum(-1)


def clock(cfg, u):
    check(cfg["steps"] == 92 and 0 <= u <= 92, "scheduler")
    return dict(step=u, kind="linear", lr=cfg["lr"] * (92 - u) / 92)


def check_row(r):
    y = r["y"]
    m = r["mask"]
    check(
        0 < len(y) == len(m) <= 8192
        and m == [1] * len(y)
        and r["N"] == sum(m)
        and dig(bytes(m)) == r["mask_sha"]
        and dig(y) == r["tokens_sha"],
        "response or mask",
    )
    check(
        not set(y[:-1]) & EOS
        and (y[-1] in EOS) == r["eos"]
        and (r["eos"] or len(y) == 8192),
        "EOS",
    )


def scoped(rows_, seen):
    check(len(rows_) == 8 and [r["slot"] for r in rows_] == list(range(8)), "slot")
    for r in rows_:
        check(r["key"] not in seen, "duplicate request")
        seen.add(r["key"])


def indices(row, left=(0, 0)):
    v = np.flatnonzero(row["mask"])
    return v, v + len(row["x"]) + left[0] - 1, v + len(row["u"]) + left[1] - 1


def consume(batch, callback):
    check(
        len(batch) == 16
        and all(r["slot"] == i % 8 and r["rank"] == i % 4 for i, r in enumerate(batch)),
        "batch",
    )
    return [callback(r) for r in batch]


def alignment(row):
    v, x, u = indices(row)
    check(
        (x + 1 == v + len(row["x"])).all() and (u + 1 == v + len(row["u"])).all(),
        "causal shift",
    )
    return dig(np.stack((v, x, u, np.asarray(row["y"])[v]), 1).astype("<i4").tobytes())


def checksum(obj):
    if torch.is_tensor(obj):
        return digest(
            [
                str(obj.dtype),
                list(obj.shape),
                digest(obj.detach().cpu().numpy().tobytes()),
            ]
        )
    if isinstance(obj, np.ndarray):
        return digest([str(obj.dtype), list(obj.shape), digest(obj.tobytes())])
    if isinstance(obj, dict):
        return digest([(str(k), checksum(v)) for k, v in obj.items()])
    if isinstance(obj, (tuple, list)):
        return digest([checksum(v) for v in obj])
    return digest(obj)


def adamw(params, cfg):
    check(all(p.device.type == "cpu" for p in params), "CPU candidate only")
    return torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=tuple(cfg["adamw_betas"]),
        weight_decay=cfg["weight_decay"],
        eps=cfg["eps"],
        foreach=False,
    )


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.random.default_generator.manual_seed(42)


schedule = clock
BACKEND = "zero_v2"
EOS = {151643, 151645}
ARMS = ("F0", "F1", "F2", "F3", "F4", "F3-Clip")


def parameters(net):
    return [p for p in net.parameters() if p.requires_grad]


def cpu_streams():
    return [torch.Generator().manual_seed(42 + i).get_state() for i in range(4)]


@dataclass
class State:
    version: str
    ema: torch.Tensor | None
    updates: int = 0
    history: list = field(default_factory=list)
    streams: list = field(default_factory=cpu_streams)

    clock = staticmethod(schedule)
    cpu_backend = BACKEND
    cuda_backend = "unified_cuda/1"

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
        npstate = np.random.get_state()
        check(self.version == fingerprint(flat(parameters(net))), "student changed")
        return dict(
            identity=identity,
            consumed_batches=self.cursor,
            cursor=self.cursor,
            optimizer_updates=self.updates,
            scheduler=self.clock(cfg, self.updates),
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

    @classmethod
    def validate(cls, pkt, cfg, sd):
        n, u = pkt["cursor"], pkt["optimizer_updates"]
        check(
            0 < n <= 64
            and n
            == pkt["consumed_batches"]
            == pkt["recovery_generation"]
            == len(pkt["history"])
            == pkt["lora_generation"] - 1,
            "generation",
        )
        check(
            u == sum(bool(v["N"]) for v in pkt["history"])
            and pkt["scheduler"] == cls.clock(cfg, u),
            "updates",
        )
        check(
            pkt["optimizer"]["param_groups"][0]["lr"] == cls.clock(cfg, u)["lr"],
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
        check(len(rng["logical"]) == 4, "logical RNG")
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
            == (cls.cuda_backend if parameters(net)[0].is_cuda else cls.cpu_backend),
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
        if self.replay:
            manifest["replay"] = self.replay
        publish(self.root / "recovery.json", manifest)
        return manifest

    def load(self, resume, verify=None):
        dirs = sorted(self.root.glob("step-*"))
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
            self.replay = last.get("replay")
            if self.replay is not None:
                r = self.replay["record"]
                check(
                    digest(r) == self.replay["head"]
                    and r["identity"] == self.ident
                    and r["cursor"] == last["generation"] + 1 <= 64
                    and r["parent"] == last["head"]
                    and digest(r["evidence"]) == r["transaction"],
                    "replay binding",
                )
        for n, d in enumerate(dirs, 1):
            path = d / "state.pt"
            check(
                d.name == f"step-{n:03}"
                and all(
                    f.is_file() and not f.is_symlink()
                    for f in (path, d / "commit.json")
                )
                and not d.is_symlink(),
                "checkpoint files",
            )
            rec = read(d / "commit.json")
            check(
                rec["identity"] == self.ident
                and rec["cursor"] == n
                and rec["parent"] == self.parent
                and sha(path) == rec["sha"],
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
        pkt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        check(
            pkt["identity"] == self.ident
            and pkt["cursor"] == n
            and pkt["version"] == rec["version"]
            and digest(pkt["transaction"]) == rec["transaction"]
            and checksum(pkt) == rec["state"],
            "checkpoint",
        )
        return pkt


class PairedState(State):
    clock = staticmethod(clock)
    cpu_backend = "rq3-synthetic/1"
    cuda_backend = "rq3-frozen/1"

    def capture(self, net, opt, cfg, identity, transaction):
        pkt = super().capture(net, opt, cfg, identity, transaction)
        if identity["backend_identity"] == self.cuda_backend:
            pkt["rng"]["device"] = torch.cuda.get_rng_state()
        return pkt

    @classmethod
    def restore(cls, pkt, expected, net, opt, cfg, sd):
        state = super().restore(pkt, expected, net, opt, cfg, sd)
        if expected["backend_identity"] == cls.cuda_backend:
            torch.cuda.set_rng_state(pkt["rng"]["device"])
        return state

    @classmethod
    def validate(cls, pkt, cfg, sd):
        n, u, e, r = super().validate(pkt, cfg, sd)
        check(
            n == u <= 46 and not sd and pkt["transaction"]["next"] == u + 1,
            "offline cursor",
        )
        group = pkt["optimizer"]["param_groups"][0]
        check(
            tuple(group["betas"]) == tuple(cfg["adamw_betas"])
            and group["eps"] == cfg["eps"]
            and group["weight_decay"] == cfg["weight_decay"]
            and bool(group["fused"])
            == (pkt["identity"]["backend_identity"] == cls.cuda_backend),
            "optimizer binding",
        )
        return n, u, e, r
