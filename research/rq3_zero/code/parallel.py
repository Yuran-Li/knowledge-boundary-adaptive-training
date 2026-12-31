"""Four independent logical streams, one optimizer. Local Linux workers only."""

import os
import sys
import socket
import tempfile
import time
import subprocess
import contextlib
import signal
import ctypes
import json
from pathlib import Path
from itertools import product

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # Do not orphan a model if its owner dies during startup.
    parent = int(sys.argv[1])
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise SystemExit(1)

import torch
import zero
import f4
import tools
import runtime
from tools import check, dig, parameters, flat, unpack, fingerprint


def placement(parts, count):
    """Exact minimax on four ranks, using only pre-step lengths."""
    check(type(count) is int and 1 <= count <= 4 and len(parts) == 4, "device count")

    def work(row):
        x = len(row["x"]) + len(row["y"])
        u = len(row["u"]) + len(row["y"])
        return 3 * x * (8192 + x) + u * (8192 + u)

    costs = [sum(map(work, rows)) for rows in parts]

    # Symmetric physical replicas. Label them by first appearance.
    def key(groups):
        return (max(sum(costs[j] for j in g) for g in groups), groups)

    if count == 1:
        return ((0, 1, 2, 3),)
    if count == 4:
        return ((0,), (1,), (2,), (3,))
    possible = []
    for a in product(range(count), repeat=4):
        groups = tuple(
            tuple(j for j, d in enumerate(a) if d == i) for i in range(count)
        )
        if (
            all(groups)
            and tuple(sorted(groups)) == groups
            and max(map(len, groups)) <= 2
        ):
            possible.append(groups)
    return min(possible, key=key)


def wire(state):
    return state.numpy().tobytes().hex()


def decode(raw):
    return torch.frombuffer(bytearray.fromhex(raw), dtype=torch.uint8)


def forward_task(version, row):
    """Stable probe address. A future executor must return positions in row order."""
    return version, row["key"], tools.dig([row[k] for k in ("x", "u", "y", "mask")])


class LocalProbe:
    """One frozen teacher and a specific student version, owned by this process."""

    def __init__(self, version):
        self.version = version
        self.rows = []

    def prepare(self, net, row, chunk, batch_size, cfg, observed=None, *, probe_engine):
        version, key, identity = forward_task(self.version, row)
        t, w, stats = zero.prepare(
            net, row, chunk, batch_size, cfg, observed, probe_engine=probe_engine
        )
        points = []
        if observed:
            (p,) = observed
            w3, w4 = p.w3.tolist(), p.w4.tolist()
            for i, (n, L, B, flags) in p.meta.items():
                h, qy, py, qh, ph, g = p.signals[i]
                z = p.suffixes.get(i, ())
                check(n == len(z), "suffix")
                y = row["y"][i]
                points.append(
                    dict(
                        t=i,
                        y=y,
                        h=h,
                        a=y if g >= 2 else h,
                        g=g,
                        py=py,
                        qy=qy,
                        ph=ph,
                        qh=qh,
                        z=list(z),
                        n=n,
                        L=L,
                        B=B,
                        flags=flags,
                        w3=w3[i],
                        w4=w4[i],
                    )
                )
        self.rows.append(
            dict(
                key=key,
                version=version,
                identity=identity,
                qid=row["qid"],
                rank=row["rank"],
                N=row["N"],
                points=points,
                **{k: dig(row[k]) for k in ("x", "u", "y", "mask")}
            )
        )
        return t, w, stats


@contextlib.contextmanager
def saturated(cap):
    hits = []
    if cap is None:
        yield hits
        return
    m = sys.monitoring
    slot = next(i for i in range(6) if m.get_tool(i) is None)
    code = tools.bounded_kl.__code__

    def record(c, off, result):
        v = sys._getframe(1).f_locals
        if v["cap"] is not None:
            hits.append((v["raw"].detach() > v["cap"]).sum())

    m.use_tool_id(slot, "signed term observer")
    try:
        m.register_callback(slot, m.events.PY_RETURN, record)
        m.set_local_events(slot, code, m.events.PY_RETURN)
        yield hits
    finally:
        m.set_local_events(slot, code, 0)
        m.register_callback(slot, m.events.PY_RETURN, None)
        m.free_tool_id(slot)


def run_groups(
    net, shared, version, assignments, spec, chunk, engine, probe_factory=LocalProbe
):
    ps = parameters(net)
    gpu = ps[0].is_cuda
    rng = torch.cuda if gpu else torch
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    versions = [p._version for p in net.parameters()]
    saved = rng.get_rng_state()
    net.train()
    start = time.monotonic()
    out = []
    try:
        for rank, rows, stream in assignments:
            begin = time.monotonic()
            net.zero_grad(set_to_none=True)
            rng.set_rng_state(decode(stream))
            executor = probe_factory(version)
            backward = f4.bind(zero.backward, prepare=executor.prepare)
            stats = []
            with saturated(spec["term_cap"]) as hits:
                for row in rows:
                    check(
                        row["rank"] == rank
                        and row["arm"] == spec["arm"]
                        and sum(row["mask"]) == row["N"] > 0,
                        "assignment",
                    )
                    stats.append(
                        dict(backward(net, row, chunk, spec, probe_engine=engine))
                    )
            state = wire(rng.get_rng_state())
            check(
                versions == [p._version for p in net.parameters()]
                and all(
                    (p.grad is not None) == p.requires_grad for p in net.parameters()
                ),
                "model drift",
            )
            t = time.monotonic()
            shared[rank].copy_(flat([p.grad for p in ps]))
            copied = time.monotonic() - t
            terms = int(torch.stack(hits).sum()) if hits else 0
            out.append(
                dict(
                    rank=rank,
                    stream=state,
                    rows=executor.rows,
                    stats=stats,
                    saturated=terms,
                    copy_s=copied,
                    seconds=time.monotonic() - begin,
                )
            )
    finally:
        net.zero_grad(set_to_none=True)
        rng.set_rng_state(saved)
    return dict(
        results=out,
        seconds=time.monotonic() - start,
        peak=torch.cuda.max_memory_allocated() if gpu else 0,
    )


def view(fd, size):
    return torch.from_file(
        "/proc/self/fd/" + str(fd), shared=True, size=5 * size, dtype=torch.float32
    ).view(5, size)


class Channel:
    """Bound whole messages, including partial writes to a stopped peer."""

    def __init__(self, fd, timeout=None):
        self.sock = socket.socket(fileno=fd)
        self.timeout = timeout

    def send(self, x):
        payload = json.dumps(x, allow_nan=False, separators=(",", ":")).encode()
        self.sock.settimeout(self.timeout)
        self.sock.sendall(len(payload).to_bytes(8, "big") + payload)

    def recv(self, deadline=None):
        def exact(n):
            chunks = bytearray()
            while len(chunks) < n:
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("replica response")
                    self.sock.settimeout(left)
                data = self.sock.recv(n - len(chunks))
                if not data:
                    raise EOFError("replica closed")
                chunks.extend(data)
            return chunks

        return json.loads(exact(int.from_bytes(exact(8), "big")))

    def close(self):
        self.sock.close()


def serve(pipe, fd, size):
    torch.set_num_threads(1)
    shared = view(fd, size)
    model, source, initial = pipe.recv()
    check(source == tools.sha(Path(__file__).with_name("protocol.json")), "source")
    if model is None:
        from kv_check import network

        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU fixture")
        net = network()
    else:
        net = runtime.setup(Path(model))[0]
    ps = parameters(net)
    version = fingerprint(flat(ps))
    check(initial == version, "worker initial state")
    pipe.send(("ready", version))
    while True:
        msg = pipe.recv()
        if msg is None:
            return
        op, expected, *args = msg
        if op == "install":
            with torch.no_grad():
                for p, v in zip(ps, unpack(shared[4], ps), strict=True):
                    p.copy_(v)
            version = fingerprint(flat(ps))
            check(expected == version, "replica version")
            pipe.send(("installed", version))
        else:
            check(op == "run" and version == expected, "stale replica")
            reply = run_groups(net, shared, version, *args)
            pipe.send(("result", version, reply))


class Team:
    """Per-run process group. No model state is committed by helpers."""

    def __init__(self, net, devices, model, *, timeout=1800):
        self.devices = tuple(devices)
        self.net = net
        self.model = model
        self.timeout = timeout
        self.workers = []
        self.fd = None
        self.ready = False
        self.count = len(self.devices)
        self.version = None
        self.profile = {}
        self.synthetic = model is None
        check(
            1 <= self.count <= 4
            and len(set(self.devices)) == self.count
            and all(str(i).isdigit() for i in self.devices),
            "devices",
        )
        check(self.synthetic == (not next(net.parameters()).is_cuda), "backend")
        if not self.synthetic:
            check(
                os.environ["CUDA_VISIBLE_DEVICES"] == str(devices[0])
                and torch.cuda.device_count() == 1,
                "primary device",
            )

    def receive(self, w, op, version, deadline):
        proc, pipe = w
        msg = pipe.recv(deadline)
        check(proc.poll() is None and msg[:2] == [op, version], "replica reply")
        return msg

    def __enter__(self):
        check(not self.ready and self.fd is None, "active team")
        try:
            size = sum(p.numel() for p in parameters(self.net))
            if hasattr(os, "memfd_create"):
                self.fd = os.memfd_create("zero-step", os.MFD_CLOEXEC)
            else:
                with tempfile.TemporaryFile() as tmp:
                    self.fd = os.dup(tmp.fileno())
            os.ftruncate(self.fd, 5 * size * 4)
            self.shared = view(self.fd, size)
            self.version = fingerprint(flat(parameters(self.net)))
            source = tools.sha(Path(__file__).with_name("protocol.json"))
            for i in self.devices[1:]:
                env = dict(
                    os.environ, CUDA_VISIBLE_DEVICES="" if self.synthetic else str(i)
                )
                with contextlib.ExitStack() as stack:
                    a, b = socket.socketpair()
                    stack.enter_context(a)
                    stack.enter_context(b)
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-IBu",
                            __file__,
                            str(os.getpid()),
                            str(b.fileno()),
                            str(self.fd),
                            str(size),
                        ],
                        env=env,
                        pass_fds=(b.fileno(), self.fd),
                    )
                    pipe = Channel(a.detach(), self.timeout)
                    self.workers.append((proc, pipe))
                    pipe.send(
                        (
                            str(self.model) if self.model is not None else None,
                            source,
                            self.version,
                        )
                    )
            end = time.monotonic() + self.timeout
            for w in self.workers:
                self.receive(w, "ready", self.version, end)
            self.ready = True
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        self.ready = False
        for proc, pipe in self.workers:
            pipe.timeout = 0.1
            with contextlib.suppress(OSError):
                pipe.send(None)
            pipe.close()
        for proc, pipe in self.workers:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        self.workers.clear()
        self.shared = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *args):
        self.close()

    def install(self, ps, version):
        t = time.monotonic()
        if self.workers:
            self.shared[4].copy_(flat(ps))
            for proc, c in self.workers:
                c.send(("install", version))
            for w in self.workers:
                self.receive(w, "installed", version, t + self.timeout)
        self.version = version
        self.profile["sync_s"] = time.monotonic() - t

    def reduced(self, start):
        if not self.synthetic:
            torch.cuda.synchronize()
        self.profile["reduce_s"] = time.monotonic() - start

    def compute(self, e, parts, n):
        check(
            self.ready and e.net is self.net and self.count == len(self.workers) + 1,
            "inactive team",
        )
        if self.version != e.state.version:
            self.install(e.ps, e.state.version)
        groups = placement(parts, self.count)
        self.assignment = groups
        self.triggered = set()
        self.candidates = set()
        self.profile = dict(step=n, placement=groups, devices_at_launch=self.devices)

        def work(g):
            return (
                [(j, parts[j], wire(e.state.streams[j])) for j in g],
                e.spec,
                e.cfg["logits_chunk"],
                e.probe_engine,
            )

        start = time.monotonic()
        for (_, c), g in zip(self.workers, groups[1:], strict=True):
            c.timeout = self.timeout
            c.send(("run", self.version, *work(g)))
        replies = [run_groups(e.net, self.shared, self.version, *work(groups[0]))]
        for w in self.workers:
            replies.append(
                self.receive(w, "result", self.version, start + self.timeout)[2]
            )
        wall = time.monotonic() - start
        records = {}
        timings = []
        for group, reply in zip(groups, replies, strict=True):
            check(
                tuple(q["rank"] for q in reply["results"]) == group,
                "wrong logical rank",
            )
            timings.append(
                dict(
                    active=reply["seconds"],
                    slack=wall - reply["seconds"],
                    peak=reply["peak"],
                )
            )
            for v in reply["results"]:
                j = v["rank"]
                check(
                    j not in records and len(v["stats"]) == len(v["rows"]) == 4,
                    "incomplete rank",
                )
                for row, r, h in zip(parts[j], v["rows"], v["stats"], strict=True):
                    check(
                        (r["version"], r["key"], r["identity"])
                        == forward_task(self.version, row)
                        and r["rank"] == j,
                        "probe identity",
                    )
                    if h.get("triggered_response"):
                        self.triggered.add(row["qid"])
                    if h.get("candidate_response"):
                        self.candidates.add(row["qid"])
                records[j] = v
        self.profile.update(
            group_wall=wall,
            devices=timings,
            ranks=[
                {k: records[j][k] for k in ("seconds", "copy_s", "stats")}
                for j in range(4)
            ],
        )
        self.rows = [r for j in range(4) for r in records[j]["rows"]]
        self.saturated = sum(v["saturated"] for v in records.values())
        streams = [decode(records[j]["stream"]) for j in range(4)]
        stats = [r for j in range(4) for r in records[j]["stats"]]
        return list(self.shared[:4]), streams, stats


if __name__ == "__main__":
    with contextlib.closing(Channel(int(sys.argv[2]))) as pipe:
        serve(pipe, int(sys.argv[3]), int(sys.argv[4]))
