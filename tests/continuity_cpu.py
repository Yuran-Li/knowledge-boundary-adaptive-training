"""Independent processes, synthetic CPU states and real native checkpoint schema."""

from pathlib import Path
import os, sys, random, types, subprocess as sp, time, hashlib, shutil, io, json, tempfile, contextlib
from unittest.mock import patch

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
import numpy as np, torch
from research import journal as j, puller, bridge, continuity, worker_hook as hook
from research.isdpo import kernel
from src.kbat import grpo, router_b
from src.kbat.common import digest, write
from src.kbat.baseline.state import schedule
from safetensors.torch import save_file

assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and __debug__
torch.set_num_threads(1)
TOL = 0.0


def fail(fn, *args):
    try:
        fn(*args)
    except (ValueError, KeyError, OSError, RuntimeError, EOFError):
        return
    raise AssertionError("expected rejection " + fn.__name__)


def fp(weights):
    hh = hashlib.sha256()
    for k, v in sorted(weights.items()):
        hh.update(k.encode())
        hh.update(v.detach().numpy().tobytes())
    return hh.hexdigest()


def config(method):
    return dict(method=method, steps=64, lr=0.001, rollout_seed=100000)


def initial():
    return torch.linspace(-0.35, 0.75, 160)


def ident(method):
    return dict(
        recipe=digest(config(method)),
        run="test-" + method,
        method=method,
        model="qwen3-4b",
        instance="simA",
        generation="g0",
        commit="a" * 40,
        content=digest("test"),
        config=digest(config(method)),
        protocol=digest("frozen"),
        world=[4, 4],
        scope="fixture",
        fork=None,
        total=8,
        selection="level1",
        initial=fp({"lora": initial()}),
        order=digest(list(range(8))),
    )


def nextdraw():
    return [random.random(), float(np.random.random()), float(torch.rand(()))]


def run(d, method, start, end, root=None, crash=False, native_run=None):
    i = ident(method)
    cfg = config(method)
    isd = method.startswith("isdpo")
    z = torch.nn.Parameter(initial())
    ema = z.detach().clone()
    opt = torch.optim.AdamW([z], lr=cfg["lr"])
    rng = [torch.Generator().manual_seed(x) for x in [16, 25, 31]]
    random.seed(162)
    np.random.seed(161)
    torch.manual_seed(160)
    rt = types.SimpleNamespace(
        write=write,
        sample=lambda *x: None,
        adapter=lambda n: {"lora": n.detach()},
        fingerprint=fp,
    )
    hook.attach(rt, dict(identity=i))
    u = 0
    if start:
        tag = f"{start:03}"
        c = j.get(d / f"commit-{tag}.json")
        s = j.tensors(
            d / c["file"],
            i,
            start,
            c["updates"],
            c["version"],
            c,
            j.get(d / f"extra-{tag}.json"),
        )
        z.data.copy_(s["adapter"]["lora"])
        opt.load_state_dict(s["optimizer"])
        if isd:
            ema = s["ema"].clone()
        u = s["updates"]
        for gen, r in zip(rng, s["ranks"], strict=True):
            gen.set_state(torch.tensor(list(r["cpu"]), dtype=torch.uint8))
        random.setstate(s["python"])
        torch.set_rng_state(s["cpu"])
        rt.write(d / "reload-synthetic.json", dict(step=start))
        pipes = []

        class Pipe:
            def send(self, x):
                self.x = x

            def poll(self, n):
                return True

            def recv(self):
                return ("synced", self.x[3], self.x[2], self.pid)

        for rank in range(4):
            p = Pipe()
            p.pid = rank
            pipes.append((p, p))
        rt.sample(pipes, z, i["run"], cfg, start + 1, c["version"], [], d)
        assert j.get(d / f"recovery-sync-{start+1:03}.json")["ranks"] == 4
    else:
        d.mkdir(parents=True)
        j.put(d / "plan.json", dict(config=cfg, order_sha=i["order"]))
    for n in range(start + 1, end + 1):
        before = fp({"lora": z})
        tag = f"{n:03}"
        actions = []
        terms = []
        opt.zero_grad()
        groups = [["mixed"], ["zero"], ["skip"], ["mixed", "zero"]][(n - 1) % 4]
        for kind in groups:
            rewards = {"mixed": "10100U11", "zero": "00000000", "skip": "11111111"}[
                kind
            ]
            a = router_b.decide(
                rewards,
                {"grpo": "GRPO-only", "m1": "M1", "m1-f": "M1-F"}.get(method, "I-SDPO"),
            )
            actions.append(a.action)
            noise = sum(nextdraw()) + sum(
                float(torch.rand((), generator=t)) for t in rng
            )
            lp = (z * noise).log_softmax(-1)
            target = (ema.flip(0) if isd else initial().flip(0)).unsqueeze(0)
            if a.action == "GRPO":
                old = lp.detach() - 0.02
                terms.append(
                    grpo.policy(
                        grpo.ORIGINAL if method == "isdpo" else grpo.STANDARD,
                        lp,
                        old,
                        None if method == "isdpo" else old - 0.1,
                        1.0,
                    )[0].mean()
                )
            elif a.action == "SDPO":
                terms.append(
                    kernel.terms(
                        kernel.target(target),
                        z[None, :],
                        torch.zeros(1),
                        torch.tensor([-0.2]),
                    )[0].sum()
                )
            elif a.action == "OPSD":
                f, r, *_ = kernel.directions(target.log_softmax(-1), lp[None, :])
                terms.append((r if method == "m1" else f).mean())
        loss = None
        if terms:
            cost = sum(terms) / len(terms)
            cost.backward()
            loss = cost.item()
            opt.step()
            if crash:
                os._exit(71)
            u += 1
            opt.param_groups[0]["lr"] = schedule(cfg, u)["lr"]
            if isd:
                kernel.ema_update(ema, z.detach())
        after = fp({"lora": z})
        assert (after != before) == bool(terms)
        sync = d / "online" / f"step-{n+1:03}" / "adapter_model.safetensors"
        sync.parent.mkdir(parents=True, exist_ok=True)
        save_file({"lora": z.detach()}, sync)
        row = d / f"step-{tag}.json"
        grade = d / f"graded-{tag}.json"
        write(
            row,
            dict(
                actions=actions,
                loss=loss,
                sync_sha=j.sha(sync),
                post_version=after,
                lr=opt.param_groups[0]["lr"],
                batch=n,
            ),
        )
        write(grade, dict(groups=groups))
        rank = [
            dict(
                cpu=bytes(g.get_state().numpy()),
                gpu=b"cpu-fixture-only",
                python=random.getstate(),
            )
            for g in rng
        ]
        s = dict(
            config=cfg,
            step=n,
            cursor=n,
            sampler=n,
            run=native_run or i["run"],
            version=after,
            updates=u,
            method=dict(presentations=16 * n),
            schedule=schedule(cfg, u),
            adapter={"lora": z.detach()},
            optimizer=opt.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.tensor([0], dtype=torch.uint8),
            python=random.getstate(),
            ranks=rank,
        )
        if isd:
            s.update(ema=ema, ema_updates=u)
        state = d / f"state-{tag}.pt"
        torch.save(s, d / "pending.pt")
        (d / "pending.pt").rename(state)
        c = dict(
            step=n,
            file=state.name,
            version=after,
            updated=bool(terms),
            updates=u,
            before=before,
            sha=j.sha(state),
            row=j.sha(row),
            scoring=j.sha(grade),
            plan=digest(j.get(d / "plan.json")),
        )
        if isd:
            c.update(ema_after=digest(ema.numpy().tobytes()))
        rt.write(d / f"commit-{tag}.json", c, True)
        if root:
            files = [
                state,
                grade,
                row,
                d / f"commit-{tag}.json",
                d / f"extra-{tag}.json",
                sync,
            ]
            if n == 1:
                files.append(d / "plan.json")
            j.spool(
                root,
                {"train/" + str(f.relative_to(d)): f for f in files},
                i,
                {},
                "attempt",
                n,
                u,
                after,
            )
    chain = [j.get(d / f"commit-{k:03}.json") for k in range(1, end + 1)]
    assert all(a["version"] == b["before"] for a, b in zip(chain, chain[1:]))
    return dict(
        student=z.tolist(),
        ema=ema.tolist() if isd else None,
        optimizer={k: v.tolist() for k, v in opt.state[z].items()},
        next_draw=nextdraw(),
        helpers=[torch.rand(1, generator=g).item() for g in rng],
        updates=u,
        lr=opt.param_groups[0]["lr"],
        cursor=end,
        next_id=16 * end + 1,
        next_seed=100000 + end * 128,
        chain=[
            (v["version"], v["before"], v["row"], v["scoring"], v["updates"])
            for v in chain
        ],
        rows=[j.get(d / f"step-{k:03}.json") for k in range(1, end + 1)],
    )


def conf(base, method):
    i = ident(method)
    return dict(
        mode="local",
        source=str(base / "A" / method / "export"),
        vault=str(base / "Lab"),
        identity=digest(i),
        **{k: i[k] for k in ("run", "generation", "instance")},
    )


def vault(c):
    return Path(c["vault"]) / c["run"] / c["instance"] / c["generation"]


def child(base, mode, t):
    if mode == "A":
        for method in j.METHODS:
            a = base / "A" / method
            j.put(a / "expected", run(a / "control", method, 0, 8))
            run(a / "train", method, 0, 4, a / "export")
        return
    if mode == "crash":
        run(base / "B/isdpo-kbat/train", "isdpo-kbat", 4, 5, crash=True)
        raise AssertionError
    from portable.cpu_isolate import restrict

    os.environ["TMPDIR"] = os.environ["HOME"] = tempfile.tempdir = str(base / "B")
    abi = restrict(t, repo, base / "B", readonly=True)
    fail((base / "A/grpo/expected").read_bytes)
    fail((base / "Lab/test-grpo/simA/g0/VERIFIED").read_bytes)
    for method in j.METHODS:
        b = base / "B" / method
        j.put(b / "observed", run(b / "train", method, 4, 8))
    assert not torch.cuda.is_initialized()
    j.put(
        base / "B/isolation",
        dict(abi=abi, A_denied=True, vault_denied=True, device="cpu"),
    )


def tests(base, t):
    cmd = [sys.executable, "-IB", __file__, base, t]
    sp.run([*cmd, "A"], check=True)
    errors = []
    stats = {}
    for method in j.METHODS:
        c = conf(base, method)
        d = vault(c)
        first = puller.pull(c, d, True)
        again = puller.pull(c, d, True)
        assert first["verified"] == 4 and again["payload"] == 0
        continuity.materialize(d, c["identity"], base / "B" / method)
        stats[method] = dict(bytes=first["payload"], repeat=again["payload"])
    assert sp.run([*cmd, "crash"]).returncode == 71
    sp.run([*cmd, "B"], check=True)
    for method in j.METHODS:
        a = j.get(base / "A" / method / "expected")
        b = j.get(base / "B" / method / "observed")
        assert a == b and a["rows"][2]["loss"] == None
        stats[method].update(
            max_abs=0,
            updates=b["updates"],
            cursor=b["cursor"],
            next_seed=b["next_seed"],
            chain=digest(b["chain"]),
            actions=[z["actions"] for z in b["rows"]],
        )
    j.put(
        base / "continuity.json",
        dict(
            tolerance=TOL,
            methods=stats,
            isolation=j.get(base / "B/isolation"),
            failures=errors,
            mode="CPU synthetic, native hooks and journal",
            status="CPU_PASS",
        ),
    )
    faults(base)


def faults(base):
    c = conf(base, "m1")
    d = vault(c)
    root = Path(c["source"])
    prior = j.pointer(d)
    i = ident("m1")
    identity = digest(i)
    old = j.loadpoint(d, prior)
    m0 = old
    assert not puller.due(
        dict(verified_head=prior, last_success=101, batch=4),
        dict(old, batch=7),
        "new",
        200,
    )
    assert puller.due(
        dict(verified_head=prior, last_success=101, batch=4),
        dict(old, batch=8),
        "new",
        200,
    )
    assert puller.due(
        dict(verified_head=prior, last_success=101, batch=4),
        dict(old, batch=5),
        "new",
        1902,
    )
    fail(j.verify, d, prior, digest(ident("grpo")))
    fail(j.pathkey, "train/../../.ssh/key")
    fail(j.pathkey, "train/foo;id")
    link = base / "link"
    link.symlink_to(d / "VERIFIED")
    fail(j.file, link)
    a = base / "A/m1/train"
    k = base / "new"
    k.write_bytes(os.urandom(32))
    with patch("research.journal.os.fsync", side_effect=OSError("write interrupted")):
        fail(
            j.spool,
            root,
            {"log/console-1.txt": k},
            i,
            {},
            "a",
            4,
            old["updates"],
            old["version"],
            "log",
        )
    assert j.pointer(root, "HEAD") == prior

    class Dead:
        def send(self, job):
            pass

        def poll(self, timeout):
            return False

    fail(hook.sync, [(None, Dead())] * 4, a, 5, old["version"], fp)
    j.put(a / "online/step-005/orphan.claim", dict(stale=True))
    assert bridge.unresolved(a, 4) == ["orphan"]
    job = base / "job"
    o = dict(name="demo", method="grpo", model="qwen3-4b", checkout=str(base / "dummy"))
    f = job / "runs/demo"
    at = f / "attempts/token"
    j.put(job / "launch.json", o)
    j.put(f / "current.json", dict(token="token"))
    j.put(at / "request.json", dict(o, token="token"))
    with j.locked(f / "run.lock"):
        assert continuity.probe(job)["decision"] == "MONITOR_ONLY"
    assert continuity.probe(job)["decision"] == "UNKNOWN_BLOCKED"
    j.put(
        at / "status.json",
        dict(status="CRASHED", ended=time.time(), children_clean=True),
    )
    assert continuity.probe(job)["decision"] == "INACTIVE"
    # An abandoned next slot must not be transferred or silently authorized.
    assert not (d / "objects/orphan.claim").exists()
    run(a, "m1", 4, 5, root)
    head = j.pointer(root, "HEAD")
    m = j.loadpoint(root, head)
    state = j.obj(root, m["files"]["train/state-005.pt"][0])
    s = torch.load(state, map_location="cpu", weights_only=True)
    s["ranks"].pop()
    torch.save(s, base / "bad.pt")
    fail(
        j.tensors,
        base / "bad.pt",
        i,
        5,
        m["updates"],
        m["version"],
        j.get(a / "commit-005.json"),
        j.get(a / "extra-005.json"),
    )
    with patch(
        "research.puller.shutil.disk_usage", return_value=types.SimpleNamespace(free=0)
    ):
        fail(puller.pull, c, d, True)
    assert j.pointer(d) == prior
    receive = puller.receive

    def interrupt(c, pairs, limit):
        for key, p in pairs:
            if key.startswith("objects/") and (root / key).stat().st_size > 1000:
                p.write_bytes((root / key).read_bytes()[:777])
                raise ConnectionError("link down")
        return receive(c, pairs, limit)

    with patch("research.puller.receive", interrupt):
        fail(puller.pull, c, d, True)
    assert j.pointer(d) == prior
    resumed = puller.pull(c, d, True)
    assert resumed["reused_partial"] == 777 and resumed["verified"] == 5
    one = sum(n for k, n in m["files"].values())
    assert resumed["payload"] + 777 <= one
    parent = d / "points" / prior
    parent.rename(d / "aside")
    fail(j.verify, d, head)
    (d / "aside").rename(parent)
    obj = j.obj(d, j.sha(state))
    original = obj.read_bytes()
    obj.write_bytes(b"broken")
    chosen, _, _, fallback = puller.select(d, expected=identity)
    assert chosen == prior and fallback
    obj.write_bytes(original)
    j.put(root / "HEAD", dict(point=prior))
    fail(puller.pull, c, d, True)
    assert j.pointer(d) == head
    j.put(root / "HEAD", dict(point=head))
    puller.pull(c, d, True)
    cfg = base / "local.json"
    j.put(cfg, c)
    # Bounded in-process daemon exercise: no detached service in CPU validation.
    import threading
    class Local:
        def __init__(self,*args,**kwargs):
            self.pid=os.getpid()
            self.thread=threading.Thread(target=puller.service,args=(cfg,"daemon"),daemon=True)
            self.thread.start()
        def poll(self):return None if self.thread.is_alive() else 1
    try:
        with patch.object(puller.sp,"Popen",Local):
            puller.service(cfg, "start")
        fail(puller.service, cfg, "start")
        puller.service(cfg, "pause")
        time.sleep(3)
        assert puller.service(cfg, "status")["daemon"]["state"] == "PAUSED"
        puller.service(cfg, "unpause")
    finally:
        puller.service(cfg, "stop")
        for _ in range(30):
            if j.get(d / "daemon.json")["state"] == "STOPPED":
                break
            time.sleep(0.5)
        assert j.get(d / "daemon.json")["state"] == "STOPPED"
    # End-of-evaluation journal with an interrupted SQLite write and pending request.
    import sqlite3

    db = base / "live.sqlite"
    with contextlib.closing(sqlite3.connect(db)) as dbh:
        dbh.execute(
            "create table generation(key text primary key,status text,owner text,content blob,checksum text)"
        )
        dbh.execute("create table scores(key text primary key,data blob)")
        dbh.execute(
            "insert into generation values (?,'inflight','test',null,null)",
            (digest("unknown"),),
        )
        dbh.commit()
        assert bridge.dbcopy(db, base / "interrupted.sqlite") == [digest("unknown")]
        dbh.execute(
            "update generation set status='done',content=?,checksum=?",
            (b"slot", digest(b"slot")),
        )
        dbh.commit()
    assert not bridge.dbcopy(db, base / "finished.sqlite")
    run(a, "m1", 5, 8, root)
    v = j.loadpoint(root, j.pointer(root, "HEAD"))
    j.spool(
        root,
        {"train/complete.json": k},
        i,
        {},
        "a",
        8,
        v["updates"],
        v["version"],
        "trained",
    )
    assert puller.pull(c, d, True)["terminal"] == "ARCHIVE_PENDING"
    j.spool(
        root,
        {"results/final.json": k},
        i,
        {},
        "a",
        8,
        v["updates"],
        v["version"],
        "archived",
    )
    assert puller.status(d)["terminal"] == "ARCHIVE_PENDING"
    assert puller.pull(c, d, True)["terminal"] == "LAB_VERIFIED"
    j.put(
        base / "faults.json",
        dict(
            status="CPU_PASS",
            ssh="REMOTE_PENDING",
            fallback=4,
            one_batch_bytes=one,
            resumed_payload=resumed["payload"],
            saved_partial=777,
            failed_bytes=resumed["failed_bytes"],
            checks="rank interrupted-write post-optimizer missing-ACK disk partial reconnect corruption missing-parent recipe duplicate-daemon stale-writer replay terminal-missing eval-inflight pause-stop unsafe-path".split(),
        ),
    )


if __name__ == "__main__":
    base, t = map(Path, sys.argv[1:3])
    if len(sys.argv) > 3:
        child(base, sys.argv[3], t)
    else:
        tests(base, t)
