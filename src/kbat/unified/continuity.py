"""Candidate local durability and transfer of ownership. Never contact a remote host."""

import fcntl, os, secrets, shutil
from contextlib import contextmanager
from ..common import check, read, digest, local, sha
from .state import publish, sync
from .replica import local_volume
from . import telemetry as tm

GIB = 1 << 30
VECTOR = 132120576 * 4


def space(root, mirror, method, start, end, *, admission):
    # Give every retained step its full tensor cost, plus evidence and staging.
    mirror.mkdir(parents=True, exist_ok=True)
    unit = (5 if method.startswith("isdpo") else 4) * VECTOR + (256 << 20)
    count = end - start if admission else 1
    needed = {}
    for path in (root, mirror):
        stat = path.stat()
        budget = needed.setdefault(stat.st_dev, [path, 0, 0])
        budget[1] += count * unit + (VECTOR if start == 0 else 0)
        budget[2] += count * 1024
    if start and not (mirror / "index.json").exists():
        needed[mirror.stat().st_dev][1] += sum(
            p.stat().st_size for p in root.rglob("*") if p.is_file()
        )
        needed[mirror.stat().st_dev][2] += start * 1024
    for path, size, inodes in needed.values():
        free = shutil.disk_usage(path).free
        v = os.statvfs(path)
        reserve = (32 if admission else 16) * GIB + unit
        tm.event(
            "storage", available=free, growth=size, reserve=reserve, inodes=v.f_favail
        )
        check(
            free >= size + reserve and (not v.f_files or v.f_favail >= inodes + 4096),
            "insufficient local growth space or inodes",
        )
    return sum(x[1] for x in needed.values())


class Ledger:
    """An exclusive, independently mounted, durable intent record for one run."""

    def __init__(self, path):
        self.path = path

    def save(self, **fields):
        doc = self.state | fields
        publish(self.path, dict(body=doc, sha=digest(doc)))
        self.state = doc

    def open(self, root, scope, identity, head, retired):
        token = root / ".owner"
        prior = root / ".restored"
        key = digest(identity)
        if self.path.exists():
            row = read(self.path)
            self.state = s = row["body"]
            check(row["sha"] == digest(s) and key == s["identity"], "ledger identity")
            if token.exists() and read(token) == s["owner"]:
                check(s["scope"] == scope and s["root"] == str(root), "moved owner")
                check(
                    head == s["head"]
                    or s["pending"] == "train"
                    and head
                    and read(root / f"step-{s['batch']+1:03}/commit.json")["parent"]
                    == s["head"]
                    and digest(read(root / f"step-{s['batch']+1:03}/commit.json"))
                    == head,
                    "rollback against ledger",
                )
                for name, h in s["claims"].items():
                    f = local(root, name)
                    check(
                        sha(f) == h and f.with_suffix(".json").is_file(),
                        "pending generation",
                    )
                return
            check(
                not s["pending"]
                and prior.exists()
                and not token.exists()
                and retired
                and head == s["head"]
                and read(prior) == dict(scope=s["scope"], head=head, point=s["point"])
                and retired == s["point"]
                and scope["generation"] != s["scope"]["generation"],
                "verified current point and explicit retirement required",
            )
            self.state = dict(s, parent=s["point"], equipment=None)
        else:
            check(
                not head and not prior.exists() and not token.exists() and not retired,
                "missing authority",
            )
            self.state = dict(
                identity=key,
                head=None,
                batch=0,
                pending=None,
                claims={},
                parent=None,
                point=None,
            )
        owner = secrets.token_hex(32)
        publish(token, owner)
        self.save(scope=scope, root=str(root), owner=owner)

    def begin(self, kind, claims=None):
        check(self.state["pending"] in (None, kind), "different unfinished operation")
        self.save(pending=kind, claims=self.state["claims"] | (claims or {}))

    def signed(self, doc, kind):
        check(self.state["pending"] in (None, kind), "pending operation")
        m = doc["manifest"]
        check(
            m["generation"] >= self.state["batch"]
            and doc["scope"] == self.state["scope"],
            "stale publication",
        )
        confirmed = self.state.get("confirmed", {})
        files = doc.get("files", {})
        check(
            all(files.get(k) == v for k, v in confirmed.items()),
            "lost evaluation archive",
        )
        self.save(
            confirmed={
                k: v
                for k, v in files.items()
                if k.startswith(("prefix/", "evaluation/"))
            },
            head=m["head"],
            batch=m["generation"],
            point=doc["point"],
            pending=None,
            claims={},
        )


@contextmanager
def ownership(args, ident, head):
    if ident["backend_identity"] != "unified_cuda/1":
        yield None
        return
    path = args.ledger
    check(
        path and args.scope and args.backup,
        "device execution requires --ledger and scoped publication",
    )
    local_volume(path)
    check(
        path.is_dir()
        and path.stat().st_dev != args.store.stat().st_dev
        and not path.is_relative_to(args.store)
        and not path.is_relative_to(args.backup)
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "private independent ledger volume required",
    )
    stem = digest(ident["run_id"])
    with local(path, stem + ".lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(local(path, stem + ".json"))
        ledger.open(args.store, args.scope, ident, head, args.retired_point)
        from .replica import intact

        intact(args.store, ledger.state.get("confirmed", {}))
        yield ledger


def hardware(platform):
    """Only called immediately before a requested device operation."""
    import subprocess

    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    info = {}
    for line in rows.splitlines():
        i, uuid, name, driver, total, cc = map(str.strip, line.split(","))
        if i in ids:
            check(
                name
                in (
                    ["NVIDIA RTX 6000 Ada Generation"]
                    if platform == "lab"
                    else ["NVIDIA RTX 6000 Ada Generation", "NVIDIA L40S"]
                )
                and cc == "8.9"
                and int(total) >= 45000
                and tuple(map(int, driver.split("."))) >= (550, 54, 15),
                "unqualified hardware",
            )
            info[i] = [uuid, name, driver, total, cc]
    check(
        len(set(ids)) == len(info) == len({v[0] for v in info.values()}) == 8
        and len({tuple(v[1:3]) for v in info.values()}) == 1,
        "mixed device inventory",
    )
    return [info[i] for i in ids]


def prepare_attempt(args, ledger, platform):
    """Keep compiler state private to this run. Never delete or auto-retry a failed job."""
    env = hardware(platform)
    prior = ledger.state.get("equipment")
    check(
        prior is None or prior == env,
        "physical environment drift; require fenced takeover",
    )
    ledger.save(equipment=env)
    root = args.store
    marker = root / ".compiler"
    if not marker.exists() or args.fresh_compile_cache:
        publish(marker, secrets.token_hex(16))
    generation = read(marker)
    import re

    check(re.fullmatch("[a-f0-9]{32}", generation), "invalid cache namespace")
    cache = local(root, ".compile/" + generation)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ.update(
        XDG_CACHE_HOME=str(cache),
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        TRITON_CACHE_DIR=str(cache / "jit"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "torch"),
    )
    tm.event("equipment", inventory=digest(env), cache=generation)
