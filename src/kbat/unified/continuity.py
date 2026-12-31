"""Candidate local durability and transfer of ownership. Never contact a remote host."""

import fcntl, os, secrets, shutil, warnings
from contextlib import contextmanager
from ..common import check, read, digest, local, sha
from .state import publish
from .epochs import total
from .replica import local_volume, published_paths, intact
from . import telemetry as tm

GIB = 1 << 30
VECTOR = 132120576 * 4


class StorageLimit(ValueError):
    """The next local transaction cannot be safely staged."""


def space(root, mirror, method, start, end, *, admission):
    mirror.mkdir(parents=True, exist_ok=True)
    # FP32 Student, Adam m/v, optional EMA and the next immutable LoRA.
    state = (4 if method.startswith("isdpo") else 3) * VECTOR
    recent = [
        p.stat().st_size
        for n in range(max(1, start - 2), start + 1)
        if (p := root / f"step-{n:03}/state.pt").is_file()
    ]
    state = max([state, *recent])
    # 128 x 8192 tokens. Allow 256 B/token for JSON, raw LP, scoring and diagnostics.
    sidecars = 128 * 8192 * 256
    unit = state + VECTOR + sidecars
    count = max(0, end - start)
    needed = {}
    for path in (root, mirror):
        budget = needed.setdefault(path.stat().st_dev, [path, 0, 0, 0])
        if count:
            initial = (
                VECTOR
                if not start
                and not (path / "online/step-001/adapter_model.safetensors").exists()
                else 0
            )
            budget[1] += initial + unit
            budget[2] += initial + count * unit
            # Per slot: intent, answer, LP, two diagnostic views and their temporaries.
            budget[3] += 128 * 8
    if start and admission:
        objects = [
            f"step-{n:03}/{f}"
            for n in range(1, start + 1)
            for f in ("commit.json", "state.pt")
        ]
        from .retention import keep

        paths = published_paths(root, objects, True)
        if (root / "recovery.json").exists():
            m = read(root / "recovery.json")
            paths = {k for k in paths if keep(m, k)}
        paths.update(
            "evaluation/" + f + ".json"
            for f in ("rows", "report", "manifest")
            if (root / "evaluation" / (f + ".json")).is_file()
        )
        budget = needed[mirror.stat().st_dev]
        for name in paths:
            src, dst = local(root, name), local(mirror, name)
            if not dst.exists():
                size = src.stat().st_size
                budget[1] += size
                budget[2] += size
                budget[3] += 1
            elif not (mirror / "index.json").exists():
                check(sha(src) == sha(dst), "partial mirror conflict")
    for path, write, forecast, inodes in needed.values():
        if not write:
            continue
        free = shutil.disk_usage(path).free
        v = os.statvfs(path)
        # Renames do not duplicate state.pt. Reserve one concurrent adapter write,
        # metadata/diagnostics and filesystem rounding on each actual filesystem.
        reserve = VECTOR + sidecars + inodes * v.f_frsize
        tm.event(
            "storage",
            available=free,
            growth=forecast,
            reserve=reserve,
            next_write=write,
            inodes=v.f_favail,
        )
        if free < write + reserve or (v.f_files and v.f_favail < inodes):
            raise StorageLimit(
                f"insufficient local growth space or inodes: {path}, next={write+reserve}, free={free}"
            )
        if admission and free < forecast + reserve:
            warnings.warn(
                f"capacity forecast below planned growth at {path}: {free} < {forecast+reserve}"
            )
    return sum(x[2] for x in needed.values())


def verified_point(root, identity, head, retired, scope):
    """Check the exact independently restored point, never just a local HEAD."""
    check(local(root, ".lab-point").is_file(), "independent Lab verification required")
    proof = read(local(root, ".lab-point"))
    doc, receipt = proof["index"], proof["verified"]
    old = doc["scope"]
    from research.unified_archive import validate

    validate(
        dict(**old, run=identity["run_id"], identity=digest([old, identity])),
        doc,
        retired,
    )
    m = doc["manifest"]
    check(
        retired
        and receipt["point"] == retired
        and receipt["batch"] == m["generation"]
        and m == read(local(root, "recovery.json"))
        and m["identity"] == identity
        and m["head"] == head
        and "replay" not in m
        and scope["generation"] != old["generation"]
        and read(local(root, ".restored")) == dict(point=retired, scope=old, head=head),
        "Lab point, explicit retirement and new generation required",
    )
    intact(root, doc["files"])
    return doc


class Ledger:
    """Local run lock and crash journal. It is not an off-host lease."""

    def __init__(self, path):
        self.path = path

    def save(self, **fields):
        doc = self.state | fields
        publish(self.path, dict(body=doc, sha=digest(doc)))
        self.state = doc

    def open(self, root, scope, identity, head, retired, *, gap=None):
        token = root / ".owner"
        prior = root / ".restored"
        key = digest(identity)
        if self.path.exists():
            check(gap is None, "cannot roll back a surviving authority")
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
                not token.exists()
                and retired
                and prior.exists()
                and scope["generation"] != s["scope"]["generation"],
                "verified current point and explicit retirement required",
            )
            if s["pending"]:
                doc = verified_point(root, identity, head, retired, scope)
                m = doc["manifest"]
                check(doc["scope"] == s["scope"], "wrong pending origin")
                if s["pending"] == "train":
                    rec = read(local(root, f"step-{m['generation']:03}/commit.json"))
                    check(
                        m["generation"] == s["batch"] + 1
                        and rec["parent"] == s["head"]
                        and digest(rec) == head
                        and rec["identity"] == identity
                        and all(
                            doc["files"].get(k) == h
                            and k.removesuffix(".claim") + ".json" in doc["files"]
                            for k, h in s["claims"].items()
                        ),
                        "unmatched pending training intent",
                    )
                else:
                    check(
                        s["pending"] == "eval"
                        and doc["phase"] == "archived"
                        and head == s["head"]
                        and m["generation"] == s["batch"] == total(identity),
                        "pending evaluation not archived",
                    )
                    from .evaluation import issued

                    keys = [r["key"] for r in read(root / "evaluation/rows.json")[::2]]
                    check(
                        all(
                            "evaluation/cache/" + k + ".json" in doc["files"]
                            for k in issued(s, keys)
                        ),
                        "pending evaluation evidence",
                    )
                check(
                    s.get("confirmed", {}).items() <= doc["files"].items(),
                    "lost evaluation archive",
                )
                s = dict(
                    s,
                    pending=None,
                    claims={},
                    head=head,
                    point=retired,
                    batch=m["generation"],
                    reconciled=dict(
                        previous=s["point"], point=retired, kind=s["pending"]
                    ),
                    confirmed={
                        k: v
                        for k, v in doc["files"].items()
                        if k.startswith(("prefix/", "evaluation/"))
                    },
                )
            check(
                head == s["head"]
                and retired == s["point"]
                and read(prior) == dict(scope=s["scope"], head=head, point=retired),
                "verified current point and explicit retirement required",
            )
            self.state = dict(s, parent=s["point"], equipment=None)
        elif gap is not None:
            check(not token.exists(), "recovery requires a fresh verified restore")
            doc = verified_point(root, identity, head, retired, scope)
            n = doc["manifest"]["generation"]
            check(
                n <= gap <= total(identity), "explicit possible progress bound required"
            )
            loss = dict(
                run_id=identity["run_id"],
                identity=key,
                source="Lab VERIFIED",
                previous=doc["scope"],
                successor=scope,
                point=retired,
                verified=n,
                possible_through=gap,
                unobserved_requests="UNKNOWN",
                replay_risk_explicitly_accepted=True,
                zero_loss=False,
            )
            publish(root / ("recovery-gap-" + digest(loss) + ".json"), loss)
            self.state = dict(
                identity=key,
                head=head,
                batch=n,
                pending=None,
                claims={},
                parent=retired,
                point=retired,
                gap=loss,
                confirmed={
                    k: v
                    for k, v in doc["files"].items()
                    if k.startswith(("prefix/", "evaluation/"))
                },
            )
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
        "device execution requires local state and scoped publication",
    )
    local_volume(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(
        path.is_dir()
        and not args.store.is_relative_to(path)
        and not args.backup.is_relative_to(path)
        and not path.is_relative_to(args.store)
        and not path.is_relative_to(args.backup)
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "private local state directory required",
    )
    stem = digest(ident["run_id"])
    with local(path, stem + ".lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(local(path, stem + ".json"))
        ledger.open(
            args.store,
            args.scope,
            ident,
            head,
            args.retired_point,
            gap=getattr(args, "accept_gap_through", None),
        )

        intact(args.store, ledger.state.get("confirmed", {}))
        yield ledger


def hardware(platform, width=None):
    """Only called immediately before a requested device operation."""
    import subprocess

    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    check(
        len(ids) == len(set(ids)) == (8 if width is None else width)
        and 1 <= len(ids) <= 8
        and all(i.isascii() and i.isdigit() for i in ids),
        "device assignment does not match requested width",
    )
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            *(["--id=" + ",".join(ids)] if width is not None else []),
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
        len(info) == len({v[0] for v in info.values()}) == len(ids)
        and len({tuple(v[1:3]) for v in info.values()}) == 1,
        "mixed device inventory",
    )
    return [info[i] for i in ids]


def prepare_attempt(args, ledger, platform, *, width=None):
    """Keep compiler state private to this run. Never delete or auto-retry a failed job."""
    env = hardware(platform, width)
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
        CUDA_CACHE_PATH=str(cache / "cuda"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "torch"),
    )
    tm.event("equipment", inventory=digest(env), cache=generation)


def reward_binding(layer, pins):
    """Verify the exact relocation performed by portable.isd_assets.make."""
    from pathlib import Path
    from ..common import ROOT

    pin = local(layer, "reward_pin.json")
    mapping = local(layer, "reward-paths.json")
    check(
        sha(pin) == read(ROOT / "configs/research/native-b-v1.json")["pin"]
        and sha(mapping) == pins["reward-paths.json"],
        "reward manifest drift",
    )
    expected = read(pin)["files"]
    paths = read(mapping)
    check(paths.keys() == expected.keys(), "reward member set")
    # The frozen source names share one project root. Preserve each relative
    # role and require its exact destination under this layer's own project.
    origin = Path(os.path.commonpath(list(expected)))
    project = layer.parents[2]
    check(layer.parent == project / "runs/research", "private layer layout")
    for name, h in expected.items():
        target = local(project, Path(name).relative_to(origin))
        check(
            paths[name] == str(target) and target.is_file() and sha(target) == h,
            "reward relocation drift: " + name,
        )
    return digest(expected)


def admission_context(args, ledger, *, with_base=False):
    """Refresh live prerequisites even when the expensive device proof can be reused."""
    import sys, platform
    from pathlib import Path
    from importlib import metadata
    from research.stage1.preflight import memory, check_memory
    from ..baseline import core

    info = core.cfg(core.Q)
    # The frozen baseline prepare() sets these in its parent before spawning gate.
    os.environ.update(
        KBAT_1024_MODEL=core.Q,
        KBAT_DEVICE_LOCKS=str(core.private() / "runs/locks"),
        KBAT_WAVE=str(args.wave),
        KBAT_CHUNK=str(info["effective_chunk"]),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    versions = {k: metadata.version(k) for k in info["env"]}
    check(
        all(versions[k].split("+")[0] == v for k, v in info["env"].items()),
        "model dependencies",
    )
    core.snapshot(core.Q, True)
    m = memory()
    if args.platform == "vast":
        check_memory(m)
    else:
        check(m["shm_free"] >= 72 * GIB and m["headroom"] >= 72 * GIB, "host memory")
    prefix = Path(sys.prefix)
    if (
        prefix.name == "env"
        and prefix.parent.name == "runtime"
        and (prefix.parent / ".ready").is_file()
    ):
        from research.runtime_gate import runtime_files

        binaries = runtime_files(prefix.parent.parent)["binaries"]
    else:
        # Non-portable Lab installs need content evidence too.
        packages = set(versions) | {"triton", "xformers"}
        packages.update(
            d.name
            for d in metadata.distributions()
            if d.name and d.name.startswith("nvidia-")
        )
        binaries = {}
        for name in sorted(packages):
            dist = metadata.distribution(name)
            files = {
                str(f): sha(f.locate())
                for f in dist.files or ()
                if f.suffix == ".py" or ".so" in f.name
            }
            check(files, "missing binary evidence " + name)
            binaries[name] = digest(files)
    proc = Path("/proc")
    from ..common import ROOT

    code = {
        n: sha(ROOT / "src/kbat" / (n + ".py"))
        for n in (
            "engine",
            "devices",
            "baseline/execution",
            "baseline/preflight",
            "baseline/runtime",
            "baseline/loader",
            "unified/workers",
            "unified/device",
            "unified/continuity",
            "unified/launch",
        )
    }
    # GPU work depends on the engine and profile, not on run_id, Git HEAD, output paths
    # or the date. Hash only the validated, portable parts of a private I layer.
    order = getattr(args, "rollout_order", "original")
    if args.placement != "original" or order != "original":
        code["unified/balance"] = sha(ROOT / "src/kbat/unified/balance.py")
    if getattr(args, "hybrid", False):
        code["unified/residency"] = sha(ROOT / "src/kbat/unified/residency.py")
    private = None
    if args.isd_layer:
        protocol = read(local(args.isd_layer, "protocol.json"))
        pins = dict(protocol["pins"])
        pins.pop("nm_worker_target.py", None)  # checked by verify_layer
        pins["reward-paths.json"] = reward_binding(args.isd_layer, pins)
        private = [
            protocol["commit"],
            protocol["code"],
            sha(args.isd_layer / "stress.py"),
            pins,
        ]
    fields = dict(
        profile=[
            args.platform,
            args.wave,
            args.placement,
            args.host,
            args.pipeline,
            *([order] if order != "original" else []),
        ],
        base=info["base"],
        train=info["train"],
        probe=core.recipe(core.Q, "m1")[0],
        equipment=ledger.state["equipment"],
        code=code,
        private=private,
        boot=(proc / "sys/kernel/random/boot_id").read_text(),
        init=(proc / "1/stat").read_text().rsplit(")", 1)[1].split()[19],
        namespaces=[
            os.readlink(proc / "self/ns" / n)
            for n in ("ipc", "mnt", "pid", "net", "uts")
        ],
        cgroup=(proc / "self/cgroup").read_text(),
        cpus=sorted(os.sched_getaffinity(0)),
        quota=m["effective_cores"],
        limits=[(v["path"], v["limit"]) for v in m["cgroup"]],
        host=platform.uname()[:3],
        python=sha(sys.executable),
        versions=versions,
        binaries=binaries,
        # Exact names consumed by the frozen cu124 allocator and workspaces.
        # Keep an unset switch distinct from a present but empty one.
        allocator={
            k: os.environ.get(k)
            for k in (
                "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_NO_CUDA_MEMORY_CACHING",
                "PYTORCH_NO_HIP_MEMORY_CACHING",
                "CUBLAS_WORKSPACE_CONFIG",
                "CUDNN_FRONTEND_ATTN_DP_WORKSPACE_LIMIT",
            )
        },
        env={
            k: v
            for k, v in os.environ.items()
            if k.startswith(
                (
                    "CUDA_",
                    "VLLM_",
                    "TRITON_",
                    "TORCH",
                    "NCCL_",
                    "LD_",
                    "KBAT_WAVE",
                    "KBAT_CHUNK",
                )
            )
            and k
            not in (
                "VLLM_CACHE_ROOT",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "CUDA_CACHE_PATH",
            )
        },
    )
    if with_base:
        return digest(fields), digest(fields | dict(private=None))
    return digest(fields)


def reusable(path, context, stress, wave, *, evaluation=None):
    return proof_body(path, context, stress, wave, evaluation=evaluation) is not None


def proof_body(path, context, stress, wave, *, evaluation=None):
    from research.runtime_policy import guarded

    if not path.exists():
        return None
    try:
        record = guarded(path)
        body = record["body"]
        valid = (
            record["sha"] == digest(body)
            and body["context"] == context
            and bool(body["stress"]) == stress
            and len(body["proofs"]) == 1 + int(wave != 16)
            and all(
                p["status"] == "PASS"
                and p["restored"]
                and (evaluation is None or (p["signature"], p["model"]) == evaluation)
                and p["external_engine"]["finite"]
                and len(p["driver"]) == 8
                for p in body["proofs"]
            )
            and (not stress or body["stress"]["status"] == "PASS")
        )
        return body if valid else None
    except (ValueError, KeyError, TypeError, OSError):
        return None
