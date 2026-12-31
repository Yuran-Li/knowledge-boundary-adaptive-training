from tools import *
from objective import finite, backward
import telemetry as tm


class Trainer:

    def advance(self, log, request, through, fp):
        """Advance complete batches. The provider owns the meaning of its cursor token."""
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
                self.state.capture(self.net, self.opt, self.cfg, self.ident, tx),
            )
            with tm.span("export"):
                self.service.backup(log.export())


class Update:

    def step_optimizer(self, rows, clock=schedule):
        """Advance the optimizer once after global reduction and clipping."""
        s = self.state
        before = flat(self.ps)
        if rows:
            tm.call("optimizer", self.opt.step)
            if self.policy.ema:
                with tm.span("ema"):
                    ema_update(s.ema, flat(self.ps), alpha=self.cfg["ema_new"])
            s.updates += 1
            self.opt.param_groups[0]["lr"] = clock(self.cfg, s.updates)["lr"]
            check(
                all(
                    self.opt.state[p]["step"].item() == s.updates
                    and self.opt.state[p]["exp_avg"].dtype
                    == self.opt.state[p]["exp_avg_sq"].dtype
                    == p.grad.dtype
                    == torch.float32
                    for p in self.ps
                ),
                "optimizer cursor",
            )
        after = flat(self.ps)
        delta = float(torch.linalg.vector_norm(after - before))
        check(
            math.isfinite(delta)
            and (delta > 0) == bool(rows)
            and all(
                p.grad is None for p in self.net.parameters() if not p.requires_grad
            ),
            "update",
        )
        if rows:
            s.version = fingerprint(after)
        return after


class Device:

    def optimizer(self, ps, c):
        return torch.optim.AdamW(
            ps,
            lr=c["lr"],
            betas=tuple(c["adamw_betas"]),
            weight_decay=c["weight_decay"],
            eps=c["eps"],
            fused=True,
        )


class ZeroState(PairedState):
    clock = staticmethod(clock)
    cpu_backend = "zero_offline_v2/synthetic_only"
    cuda_backend = "zero_offline_v2/real"

    @classmethod
    def validate(cls, p, cfg, sd):
        # Parent validators encode a different 46/64-step horizon.
        n = p["cursor"]
        o = p["optimizer"]
        (g,) = o["param_groups"]
        rng = p["rng"]
        real = p["identity"]["backend_identity"] == cls.cuda_backend
        check(
            not sd
            and p["ema"] is None
            and 0 < n <= 92
            and n
            == p["optimizer_updates"]
            == p["consumed_batches"]
            == len(p["history"])
            == p["recovery_generation"]
            == p["lora_generation"] - 1
            == p["transaction"]["next"] - 1,
            "cursor",
        )
        check(
            p["scheduler"] == clock(cfg, n)
            and g["lr"] == clock(cfg, n)["lr"]
            and tuple(g["betas"]) == tuple(cfg["adamw_betas"])
            and g["eps"] == cfg["eps"]
            and g["weight_decay"] == cfg["weight_decay"]
            and bool(g["fused"]) == real,
            "optimizer",
        )
        check(
            len(rng["logical"]) == 4
            and all(
                t.dtype == torch.uint8 and t.ndim == 1 and t.numel() > 0
                for t in [rng["cpu"], *rng["logical"]]
                + ([rng["device"]] if real else [])
            ),
            "rng",
        )
        check(
            len(o["state"]) == len(p["student"])
            and fingerprint(flat(list(p["student"].values()))) == p["version"],
            "student",
        )
        for i, v in enumerate(p["student"].values()):
            m = o["state"][i]
            finite(v)
            check(
                m["step"].item() == n
                and all(
                    finite(m[k]).shape == v.shape
                    and m[k].dtype == v.dtype == torch.float32
                    for k in ("exp_avg", "exp_avg_sq")
                ),
                "moments",
            )
        for i, h in enumerate(p["history"]):
            check(
                h["N"] == 2
                and h["lr"] == clock(cfg, i)["lr"]
                and math.isfinite(h["loss"]),
                "history",
            )
        return n, n, None, rng


class ZeroTrainer(Trainer):
    ema = False

    def __init__(self, provider, net, store, *, fault=None):
        self.data = provider
        self.cfg = provider.cfg
        self.net = net
        self.ps = parameters(net)
        self.synthetic = provider.synthetic
        self.service = self.policy = self
        self.fault = fault
        check(
            all(p.requires_grad == ("lora_" in k) for k, p in net.named_parameters())
            and self.ps
            and all(
                p.is_cuda != self.synthetic and p.dtype == torch.float32
                for p in self.ps
            ),
            "trainability",
        )
        check(
            self.synthetic
            or (getattr(provider, "validated_real", False) and fault is None),
            "backend",
        )
        self.frozen = [(p, p._version) for p in net.parameters() if not p.requires_grad]
        arm = provider.arm
        check(arm in ARMS, "arm")
        bk = ZeroState.cpu_backend if self.synthetic else ZeroState.cuda_backend
        self.root = store / bk / arm
        self.ident = dict(
            method="zero_offline_v2",
            arm=arm,
            plan=provider.pin,
            config=dig(self.cfg),
            source_backend=bk,
            target_backend=bk,
            backend_identity=bk,
            initial=fingerprint(flat(self.ps)),
        )
        if self.synthetic:
            self.opt = adamw(self.ps, self.cfg)
            streams = None
        else:

            self.opt = Device.optimizer(self, self.ps, self.cfg)
            streams = [
                torch.Generator(device="cuda").manual_seed(i).get_state()
                for i in self.cfg["stream_seeds"]
            ]
        self.state = ZeroState.start(net, False, streams)

    def evidence(self, n):
        return dict(
            plan=self.data.pin,
            arm=self.data.arm,
            batch=dig(self.data.lock["batches"][n - 1]),
            next=n + 1,
        )

    def verify(self, n, rec):
        check(1 <= n <= 92 and self.evidence(n) == rec, "transaction")

    def backup(self, manifest):
        check(
            manifest["generation"] == self.state.updates
            and manifest["identity"] == self.ident,
            "local recovery publication",
        )

    def batch(self, previous):
        s = self.state
        net = self.net
        n = s.cursor + 1
        net.train()
        lr = clock(self.cfg, s.updates)["lr"]
        check(
            s.version == previous == fingerprint(flat(self.ps))
            and s.updates + 1 == n
            and self.opt.param_groups[0]["lr"] == lr,
            "pre-step",
        )
        batch = self.data.batch(n)
        parts = [[] for _ in range(4)]
        consume(batch, lambda r: parts[r["rank"]].append(r))
        grads = []
        report = Counter()
        versions = [p._version for p in net.parameters()]
        rng = torch if self.synthetic else torch.cuda
        saved = rng.get_rng_state()
        if not self.synthetic:
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        team = getattr(self, "team", None)
        if team is not None:
            grads, s.streams, records = team.compute(self, parts, n)
            for result in records:
                report.update(result)
        else:
            try:
                for rank, group in enumerate(parts):
                    net.zero_grad(set_to_none=True)
                    rng.set_rng_state(s.streams[rank])
                    for j, r in enumerate(group):
                        check(
                            r["arm"] == self.data.arm and r["N"] == sum(r["mask"]) > 0,
                            "assignment",
                        )
                        result = backward(
                            net,
                            r,
                            self.cfg["logits_chunk"],
                            fault=self.fault == (n, rank, j),
                        )
                        report.update(result)
                    s.streams[rank] = rng.get_rng_state()
                    check(
                        versions == [p._version for p in net.parameters()]
                        and all(p.grad is not None for p in self.ps),
                        "theta_pre",
                    )
                    grads.append(flat([p.grad for p in self.ps]).cpu())
            finally:
                rng.set_rng_state(saved)
        net.zero_grad(set_to_none=True)
        reduction = time.monotonic()
        aggregate(grads, self.ps)
        if team is not None:
            team.reduced(reduction)
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                self.ps, self.cfg["clip_norm"], error_if_nonfinite=True
            )
        )
        Update.step_optimizer(self, batch, clock)
        if team is not None:
            team.install(self.ps, s.version)
        check(
            all(p.grad is None and p._version == v for p, v in self.frozen), "B0 drift"
        )
        for p in self.ps:
            finite(p)
        if not self.synthetic:
            report.update(
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        s.history.append(dict(N=2, lr=lr, clip=norm, **report))
        return s.version, self.evidence(n)

    def seal(self, log):
        from safetensors.torch import save_file, load_file

        check(log.n == self.state.updates == 92, "terminal")
        dest = self.root / "final"
        if self.synthetic:
            dest.mkdir(exist_ok=True)
            f = dest / "synthetic_only.safetensors"
            expected = dict(
                sorted(
                    (k, p.detach().contiguous())
                    for k, p in self.net.named_parameters()
                    if p.requires_grad
                )
            )
            if not f.exists():
                save_file(
                    expected, str(f) + ".pending", metadata={"scope": "synthetic_only"}
                )
                os.replace(str(f) + ".pending", f)
            check(
                checksum(dict(sorted(load_file(str(f)).items()))) == checksum(expected),
                "export",
            )
        else:
            import runtime
            from runtime import publish_adapter
            from runtime import check_adapter, WEIGHT

            h = runtime.fingerprint(runtime.adapter(self.net))
            if not dest.exists():
                publish_adapter(
                    dest, lambda d: runtime.save(self.net, d, h), check_adapter
                )
            check_adapter(dest)
            check(runtime.fingerprint(load_file(str(dest / WEIGHT))) == h, "export")
        record = dict(
            identity=self.ident,
            step=92,
            version=self.state.version,
            head=log.parent,
            files={p.name: sha(p) for p in dest.iterdir() if p.is_file()},
        )
        terminal = self.root / "terminal.json"
        if terminal.exists():
            check(load(terminal) == record, "terminal mismatch")
        else:
            publish(terminal, record)
        return record

    def run(self, *, resume=False, through=92):
        check(1 <= through <= 92 and (through == 92 or self.synthetic), "horizon")
        with Journal(self.root, self.ident) as log:
            packet = log.load(resume, self.verify)
            if packet:
                self.state = ZeroState.restore(
                    packet, self.ident, self.net, self.opt, self.cfg, False
                )
                self.backup(log.export())
            check(
                log.n <= through
                and (log.n == 92 or not (self.root / "terminal.json").exists()),
                "rollback",
            )
            if log.n < through:
                paused = self.advance(
                    log, self.root / "PAUSE", through, self.state.version
                )
                if paused:
                    return paused
            return self.seal(log) if log.n == 92 else dict(step=log.n)
