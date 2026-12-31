"""RQ3 rolling journal. One writer, four RNG streams, no replica checkpoints."""

import time
import fcntl
import os
import contextlib
import torch
import legacy
import tools
from tools import read, publish, sha, dig, check


def folder(root, n):
    return root / f"step-{n:03}"


def selected(n):
    return n % 16 == 0 or n == 92


def receipt(rec):
    x = rec["identity"]
    return dict(
        job=x["rq3_job"],
        pin=x["protocol"],
        stage=x["stage"],
        arm=x["arm"],
        step=rec["cursor"],
        commit=dig(rec),
        state_sha=rec["sha"],
    )


def verify_packet(path, rec, cfg):
    check(
        path.is_file() and not path.is_symlink() and sha(path) == rec["sha"],
        "checkpoint digest",
    )
    pkt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(
        pkt["identity"] == rec["identity"]
        and pkt["cursor"] == rec["cursor"]
        and pkt["version"] == rec["version"]
        and dig(pkt["transaction"]) == rec["transaction"]
        and tools.checksum(pkt) == rec["state"],
        "checkpoint",
    )
    legacy.ZeroState.validate(pkt, cfg, False)
    return pkt


@contextlib.contextmanager
def exclusive(root):
    with (root / ".gc").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield


class Rolling(tools.Journal):
    def __init__(self, e):
        super().__init__(e.root, e.ident)
        self.e = e

    def finish(self, n):
        d = folder(self.root, n)
        rec = read(d / "commit.json")
        if not (d / "research.json").exists():
            x = read(self.root / ".evidence")
            check(
                x["version"] == rec["version"]
                and x["step"] == n
                and x["transaction"] == rec["transaction"]
                and x["prior"] == rec["parent"]
                and x["job"] == self.ident["rq3_job"],
                "pending evidence",
            )
            publish(d / "probes.json", x.pop("detail"))
            publish(
                d / "research.json",
                dict(x, commit=dig(rec), probes=sha(d / "probes.json")),
            )
        research = read(d / "research.json")
        check(
            research["probes"] == sha(d / "probes.json")
            and research["commit"] == dig(rec)
            and research["step"] == n
            and research["pin"] == self.ident["protocol"]
            and research["prior"] == rec["parent"],
            "receipts",
        )
        return research

    def verify(self, n):
        d = folder(self.root, n)
        rec = read(d / "commit.json")
        pkt = verify_packet(d / "state.pt", rec, self.e.cfg)
        check(
            pkt["history"][-1] == read(d / "research.json")["history"],
            "checkpoint metrics",
        )
        s = (d / "state.pt").stat()
        publish(
            d / "checked.json",
            dict(
                commit=dig(rec),
                stat=[s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns],
            ),
        )
        return pkt

    def commit(self, pkt):
        e = self.e
        n = pkt["cursor"]
        h = pkt["history"][-1]
        check(
            e.team.version == pkt["version"]
            and all(p.poll() is None for p, c in e.team.workers),
            "worker barrier",
        )
        publish(
            self.root / ".evidence",
            dict(
                job=self.ident["rq3_job"],
                step=n,
                arm=e.data.arm,
                stage=self.ident["stage"],
                history=h,
                version=pkt["version"],
                transaction=dig(pkt["transaction"]),
                detail=e.detail,
                time=time.time(),
                pid=os.getpid(),
                pin=self.ident["protocol"],
                prior=self.parent,
            ),
        )
        super().commit(pkt)
        self.finish(n)
        self.verify(n)

    def retire(self, n):
        if n < 3:
            return
        for j in (n - 1, n):
            d = folder(self.root, j)
            s = (d / "state.pt").stat()
            check(
                read(d / "checked.json")
                == dict(
                    commit=dig(read(d / "commit.json")),
                    stat=[s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns],
                ),
                "unchecked recovery",
            )
        for i in range(1, n - 1):
            d = folder(self.root, i)
            p = d / "state.pt"
            if not p.exists():
                continue
            rec = read(d / "commit.json")
            check(
                rec["identity"] == self.ident
                and read(d / "research.json")["commit"] == dig(rec)
                and p.resolve() == p
                and p.stat().st_nlink == 1,
                "retirement",
            )
            if selected(i) or (d / "transfer.json").exists():
                if not (d / "ack.json").exists():
                    continue
                ack = read(d / "ack.json")
                check(
                    ack["verified"] is True
                    and ack["manifest"] == dig(read(d / "transfer.json"))
                    and all(ack[k] == v for k, v in receipt(rec).items()),
                    "archive acknowledgement",
                )
            with p.open("rb") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                check(os.fstat(f.fileno()).st_ino == p.stat().st_ino, "retirement race")
                publish(
                    d / "retired.json",
                    dict(
                        job=self.ident["rq3_job"],
                        stage=self.ident["stage"],
                        arm=self.ident["arm"],
                        step=i,
                        commit=dig(rec),
                        sha=rec["sha"],
                        covered_by=[n - 1, n],
                    ),
                )
                p.unlink()
                tools.sync(d)

    def export(self):
        n = self.n
        files = ["commit.json", "research.json", "probes.json"]
        with exclusive(self.root):
            if selected(n):
                d = folder(self.root, n)
                manifest = dict(
                    **receipt(read(d / "commit.json")),
                    bytes=(d / "state.pt").stat().st_size,
                    records={k: [(d / k).stat().st_size, sha(d / k)] for k in files},
                )
                check(
                    not (d / "transfer.json").exists()
                    or read(d / "transfer.json") == manifest,
                    "transfer changed",
                )
                publish(d / "transfer.json", manifest)
            self.retire(n)
            m = dict(
                identity=self.ident,
                generation=n,
                head=self.parent,
                keep_last=2,
                objects=[f"step-{i:03}/{k}" for i in range(1, n + 1) for k in files]
                + [f"step-{i:03}/state.pt" for i in range(max(1, n - 1), n + 1)],
            )
            publish(self.root / "recovery.json", m)
            return m

    def load(self, resume, verify=None):
        ds = sorted(self.root.glob("step-*"))
        if not ds:
            return super().load(resume, verify)
        n = len(ds)
        check(
            resume
            and 0 < n <= 92
            and ds == [folder(self.root, i) for i in range(1, n + 1)],
            "explicit contiguous recovery",
        )
        m = (
            read(self.root / "recovery.json")
            if (self.root / "recovery.json").exists()
            else None
        )
        if m:
            check(
                m["identity"] == self.ident
                and 0 < m["generation"] <= n
                and m["generation"] >= n - 1
                and m["head"]
                == dig(read(folder(self.root, m["generation"]) / "commit.json")),
                "recovery head",
            )
        history = []
        for i, d in enumerate(ds, 1):
            rec = read(d / "commit.json")
            check(
                d.resolve() == d
                and rec["identity"] == self.ident
                and rec["parent"] == self.parent
                and rec["cursor"] == i
                and dig(rec["evidence"]) == rec["transaction"],
                "chain",
            )
            if verify:
                verify(i, rec["evidence"])
            history.append(self.finish(i)["history"])
            self.parent = dig(rec)
            if i < n - 1 and not (d / "state.pt").exists():
                retired = read(d / "retired.json")
                check(
                    retired["commit"] == self.parent and retired["sha"] == rec["sha"],
                    "retired",
                )
                if selected(i):
                    ack = read(d / "ack.json")
                    check(
                        ack["verified"] is True
                        and ack["manifest"] == dig(read(d / "transfer.json"))
                        and all(ack[k] == v for k, v in receipt(rec).items()),
                        "retired transfer",
                    )
        self.n = n
        if n > 1:
            self.verify(n - 1)
        pkt = self.verify(n)
        check(pkt["history"] == history, "history")
        return pkt
