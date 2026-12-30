"""Durable content-addressed, append-only recovery journals. No transport executes code."""

from pathlib import Path
from contextvars import ContextVar
import os, re, hashlib, json, time, stat, fcntl, tempfile, contextlib, shutil, secrets
from src.kbat.common import digest, check

HEX = r"[a-f0-9]{64}"
METHODS = ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat")
MAX = 6 << 30
META = 16 << 20
LIMIT = 400 << 30
ID = "qwen1024-isdpo-bikl-g8-8k-level1-v1"
ARM = "I-SDPO-1024"


def name(x):
    check(
        isinstance(x, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", x),
        "invalid name",
    )
    return x


def h(x):
    check(isinstance(x, str) and re.fullmatch(HEX, x), "invalid SHA256")
    return x


def direct(p):
    p = Path(p)
    check(p.is_absolute() and p.resolve() == p and not p.is_symlink(), "indirect path")
    return p


# Active only inside a pull daemon. Never interrupt publish/rename/fsync.
_cancel = ContextVar("pull_cancel", default=None)


class StopRequested(BaseException):
    """Control flow, not corruption or a retryable transport failure."""


def boundary():
    request = _cancel.get()
    if request is not None and request():
        raise StopRequested


@contextlib.contextmanager
def interruptible(request):
    token = _cancel.set(request)
    try:
        yield
    finally:
        _cancel.reset(token)


def file(p):
    boundary()
    p = direct(p)
    s = p.lstat()
    check(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, "not a private regular file")
    return p


def raw(p, limit=META):
    p = file(p)
    with p.open("rb") as f:
        b = f.read(limit + 1)
    check(len(b) <= limit, "oversized object")
    return b


def parse(b):
    def unique(x):
        check(len(x) == len(dict(x)), "duplicate field")
        return dict(x)

    return json.loads(
        b, object_pairs_hook=unique, parse_constant=lambda _: check(False, "nonfinite")
    )


def get(p):
    return parse(raw(p))


def encode(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def sha(p):
    with file(p).open("rb") as f:
        if _cancel.get() is None:
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        while chunk := f.read(1 << 20):
            h.update(chunk)
            boundary()
        return h.hexdigest()


def fs(d):
    fd = os.open(d, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def mkdir(p):
    direct(p)
    if not p.exists():
        mkdir(p.parent)
        p.mkdir(mode=0o700, exist_ok=True)
        fs(p.parent)
    check(p.is_dir(), "expected directory")
    return p


def put(p, v, once=False):
    mkdir(p.parent)
    direct(p)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(encode(v))
        f.flush()
        os.fsync(f.fileno())
    t = Path(f.name)
    try:
        if once:
            os.link(t, p)
        else:
            os.replace(t, p)
    finally:
        t.unlink(missing_ok=True)
    fs(p.parent)


@contextlib.contextmanager
def locked(path):
    mkdir(path.parent)
    direct(path)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pathkey(k):
    check(
        isinstance(k, str)
        and len(k) <= 260
        and all(
            re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", s) for s in k.split("/")
        ),
        "unsafe recovery path",
    )
    check(
        re.fullmatch(
            r"train/(plan\.json|experiment_config_diff\.md|ema_initial\.json|ZERO_UPDATES\.json|(?:state-\d{3}\.pt|(?:commit|step|bound|score|graded(?:-4k)?|auto(?:-4k)?|timing|extra)-\d{3}\.json)|online/step-\d{3}/(?:adapter_config\.json|adapter_model\.safetensors|README\.md|[0-9a-f]{64}\.(?:json|lp|claim))|gates/\d{3}-[0-9a-f]{32}/(?:gate\.json|positions\.npy)|final/(?:model\.json|adapter_config\.json|README\.md|adapter_model\.safetensors)|complete\.json|final-files\.json)|reward_cache/[0-9a-f]{64}\.json|results/[A-Za-z0-9_.-]+\.(?:json|md|csv|done|jsonl)|evaluation/live.sqlite|log/[a-z]+-[0-9]+\.txt",
            k,
        ),
        "unknown recovery file " + k,
    )
    return k


def vr(v):
    check(type(v) == int and 0 <= v <= 64, "batch out of bounds")
    return v


def validate(m):
    check(
        set(m)
        == {
            "schema",
            "identity",
            "environment",
            "parent",
            "batch",
            "updates",
            "phase",
            "files",
            "version",
            "time",
            "attempt",
            "inflight",
        }
        and m["schema"] == "kbat.point/1",
        "bad manifest",
    )
    i = m["identity"]
    check(
        set(i)
        == {
            "run",
            "instance",
            "generation",
            "method",
            "model",
            "commit",
            "content",
            "config",
            "protocol",
            "world",
            "scope",
            "fork",
            "total",
            "selection",
            "initial",
            "order",
            "recipe",
        },
        "bad identity",
    )
    for k in ["run", "instance", "generation"]:
        name(i[k])
    name(m["attempt"])
    for k in ["content", "config", "protocol", "initial", "order"]:
        h(i[k])
    h(i["recipe"])
    if i["fork"]:
        h(i["fork"])
    check(
        i["scope"] in ("formal", "fixture", "split")
        and (
            (i["scope"] == "formal" and i["total"] == 64)
            or (i["scope"] == "fixture" and i["total"] in (8, 64, 2))
            or (
                i["scope"] == "split"
                and i["total"] == 2
                and i["method"] == "isdpo-kbat"
            )
        )
        and i["method"] in METHODS
        and i["model"] == "qwen3-4b"
        and i["world"] == [4, 4]
        and i["selection"] in ["level1", "level2"]
        and re.fullmatch("[a-f0-9]{40}", i["commit"]),
        "incompatible identity",
    )
    check(
        type(m["time"]) in (int, float)
        and type(m["environment"]) is dict
        and isinstance(m["inflight"], list)
        and len(m["inflight"]) <= 4096,
        "invalid metadata",
    )
    check(
        0 <= vr(m["updates"]) <= vr(m["batch"]) <= i["total"] and m["batch"] > 0,
        "bad cursor",
    )
    check(
        m["phase"]
        in ("batch", "paused", "exit", "trained", "evaluation", "archived", "log"),
        "bad phase",
    )
    if m["phase"] in ("trained", "evaluation", "archived"):
        check(m["batch"] == i["total"], "premature completion")
    h(m["version"])
    if m["parent"] is not None:
        h(m["parent"])
    check(isinstance(m["files"], dict) and len(m["files"]) <= 50000, "file count")
    for k, v in m["files"].items():
        pathkey(k)
        check(
            isinstance(v, list)
            and len(v) == 2
            and type(v[1]) == int
            and 0 <= v[1] <= MAX,
            "file size",
        )
        h(v[0])
    return m


def pointer(root, key="VERIFIED"):
    p = root / key
    return h(get(p)["point"]) if p.exists() else None


def loadpoint(root, key):
    p = root / "points" / h(key)
    check(raw(p / "COMPLETE", 150) == encode(key), "incomplete point")
    b = raw(p / "manifest.json")
    check(digest(b) == key, "manifest hash")
    return validate(parse(b))


def chain(root, key):
    out = []
    while key:
        check(len(out) < 1024 and key not in out, "excessive ancestry")
        out.append(key)
        key = loadpoint(root, key)["parent"]
    return out[::-1]


def obj(root, key):
    return root / "objects" / h(key)


def publish(root, m, ref):
    validate(m)
    b = encode(m)
    check(len(b) <= META, "manifest limit")
    k = digest(b)
    d = mkdir(root / "points")
    dest = d / k
    if not dest.exists():
        t = Path(tempfile.mkdtemp(dir=d))
        put(t / "manifest.json", m, True)
        put(t / "COMPLETE", k, True)
        fs(t)
        t.rename(dest)
        fs(d)
    check(loadpoint(root, k) == m, "existing manifest collision")
    put(root / ref, dict(point=k, at=time.time(), batch=m["batch"], phase=m["phase"]))
    return k


def spool(
    root,
    paths,
    identity,
    env,
    token,
    batch,
    updates,
    version,
    phase="batch",
    inflight=(),
    references=None,
    rebuilding=False,
):
    with locked(root / "writer.lock"):
        # Restaging an imported prefix must not advertise a partial checkpoint.
        old = pointer(root, "HEAD") or pointer(root, "PREFIX")
        if old:
            prev = loadpoint(root, old)
            check(
                prev["identity"] == identity
                and prev["batch"] <= batch <= prev["batch"] + 1
                and prev["phase"] != "archived",
                "stream fork or terminal",
            )
        files = dict(references or {})
        check(
            not files
            or (
                identity["fork"]
                and not identity["method"].startswith("isdpo")
                and all(is_tensor(k) for k in files)
            ),
            "invalid imported references",
        )
        for k, p in paths.items():
            pathkey(k)
            p = file(p)
            before = p.stat()
            size = before.st_size
            check(size <= MAX, "source object too large")
            with p.open("rb") as src:
                os.fsync(src.fileno())
            key = sha(p)
            dst = obj(root, key)
            if not dst.exists():
                mkdir(dst.parent)
                with tempfile.NamedTemporaryFile(
                    dir=dst.parent, delete=False
                ) as f, p.open("rb") as src:
                    # CoW where supported, with the same independent hash and
                    # no shared writable inode. Full copy on ext4 or cross-device.
                    try:
                        fcntl.ioctl(f.fileno(), 0x40049409, src.fileno())
                    except OSError:
                        shutil.copyfileobj(src, f, 1 << 20)
                    f.flush()
                    os.fsync(f.fileno())
                t = Path(f.name)
                check(
                    sha(t) == key and p.stat().st_mtime_ns == before.st_mtime_ns,
                    "source changed",
                )
                t.rename(dst)
                fs(dst.parent)
            check(file(dst).stat().st_size == size, "local object truncated")
            files[k] = [key, size]
        m = dict(
            schema="kbat.point/1",
            identity=identity,
            environment=env,
            parent=old,
            batch=batch,
            updates=updates,
            version=version,
            phase=phase,
            files=files,
            time=time.time(),
            attempt=token,
            inflight=list(inflight),
        )
        return publish(root, m, "PREFIX" if rebuilding else "HEAD")


def tensors(p, i, n, u, v, c, extra):
    import torch, random, zipfile

    with zipfile.ZipFile(file(p)) as archive:
        entries = archive.infolist()
        check(
            len(entries) < 10000
            and sum(z.file_size for z in entries) <= MAX
            and all(z.compress_type == zipfile.ZIP_STORED for z in entries),
            "unexpected torch archive",
        )
    # Never import modules from an archive. No unpickling fallback.
    s = torch.load(file(p), map_location="cpu", weights_only=True, mmap=True)
    from src.kbat.baseline.state import verify_state

    cfg = s["config"]
    check(digest(cfg) == extra["recipe"], "recipe mismatch")
    verify_state(s, extra["run"], cfg, n, v)
    check(
        s["updates"] == u
        and len(s["ranks"]) == 3
        and extra["ranks"] == [0, 1, 2, 3]
        and extra["batch"] == n,
        "rank or cursor mismatch",
    )
    for j, r in enumerate([s, *s["ranks"]]):
        random.Random().setstate(r["python"])
        for field in ["cpu", "gpu"]:
            val = r[field]
            if j:
                check(type(val) == bytes and len(val) > 0, "missing rank RNG")
            else:
                check(
                    val.dtype == torch.uint8 and val.numel() > 0, "missing primary RNG"
                )
        torch.Generator().set_state(
            torch.tensor(list(r["cpu"]), dtype=torch.uint8) if j else r["cpu"]
        )
    import numpy as np

    a = extra["numpy"]
    np.random.RandomState(0).set_state(
        (a[0], np.asarray(a[1], dtype=np.uint32), *a[2:])
    )
    optim = s["optimizer"]
    (group,) = optim["param_groups"]
    params = group["params"]
    check(
        group["lr"] == s["schedule"]["lr"]
        and len(params) == len(s["adapter"]) == len(set(params))
        and list(s["adapter"]) == extra["params"],
        "optimizer map",
    )
    check(set(optim["state"]) == (set(params) if u else set()), "optimizer shards")
    hh = hashlib.sha256()
    for j, (k, t) in zip(params, s["adapter"].items(), strict=True):
        check(t.dtype == torch.float32, "non-FP32 student")

        if u:
            z = optim["state"][j]
            check(
                z["step"].item() == u
                and all(z[q].shape == t.shape for q in ("exp_avg", "exp_avg_sq")),
                "optimizer moments",
            )
    for k, t in sorted(s["adapter"].items()):
        hh.update(k.encode())
        hh.update(t.contiguous().numpy().tobytes())
    check(hh.hexdigest() == v, "student mismatch")
    if i["method"].startswith("isdpo"):
        check(
            s["ema_updates"] == u
            and s["ema"].dtype == torch.float32
            and s["ema"].numel() == sum(x.numel() for x in s["adapter"].values())
            and digest(s["ema"].contiguous().numpy().tobytes()) == c["ema_after"],
            "EMA mismatch",
        )
    return s


def qwen_shape(adapter):
    return len(adapter) == 504 and sum(t.numel() for t in adapter.values()) == 132120576


def inspect_step(root, m, files, prev, deep=True):
    i = m["identity"]
    n = m["batch"]
    s = f"{n:03}"
    u = m["updates"]

    def path(k):
        return obj(root, files["train/" + k][0])

    def js(k):
        return get(path(k))

    c = js("commit-" + s + ".json")
    r = js("step-" + s + ".json")
    p = js("plan.json")
    check(
        c["step"] == n
        and c["updates"] == u
        and c["version"] == m["version"]
        and c["file"] == "state-" + s + ".pt"
        and c["plan"] == digest(p),
        "checkpoint identity",
    )
    check(
        c["before"] == (prev["version"] if prev else i["initial"])
        and type(c["updated"]) == bool
        and c["updated"] == (c["before"] != c["version"])
        and u == (prev["updates"] if prev else 0) + int(c["updated"]),
        "invalid update transition",
    )
    for k, v in [
        (c["file"], "sha"),
        ("step-" + s + ".json", "row"),
        ("graded-" + s + ".json", "scoring"),
    ]:
        check(files["train/" + k][0] == c[v], "broken transaction " + k)
    extra = js("extra-" + s + ".json")
    check(
        extra["recipe"] == digest(p["config"])
        and extra["identity"]
        == digest(
            {k: v for k, v in i.items() if k not in ("instance", "generation", "fork")}
        )
        and extra["ranks"] == [0, 1, 2, 3]
        and extra["batch"] == n,
        "sidecar mismatch",
    )
    if i["scope"] in ("formal", "split"):
        check(
            extra["run"]
            == (ID + "-" + ARM if i["method"].startswith("isdpo") else i["run"]),
            "cross-run state",
        )
        check(extra["recipe"] == i["recipe"], "foreign recipe")
        check(
            p["order_sha"] == i["order"]
            and p["config"]["initial"] == i["initial"]
            and p["config"]["steps"] == 64,
            "order mismatch",
        )
        check(
            r["before"] == c["before"]
            and r["post_version"] == c["version"]
            and r["updates"] == u
            and r["updated"] == c["updated"]
            and len(r["shards"]) == 4
            and len(set(r["sync_ranks"])) == 4,
            "rank evidence",
        )
        check(
            r["sync_sha"]
            == files[f"train/online/step-{n+1:03}/adapter_model.safetensors"][0]
            and r["binding_sha"] == files["train/bound-" + s + ".json"][0],
            "sync or binding",
        )
        keys = js("bound-" + s + ".json")["keys"]
        check(len(set(keys)) == 128 and keys == r["keys"], "rollout keys")
        for key in keys:
            slot = js(f"online/step-{s}/{h(key)}.json")
            check(
                slot["record"]["key"] == key and digest(slot["record"]) == slot["sha"],
                "slot",
            )
            if i["method"].startswith("isdpo") and n > 1:
                lp = js(f"online/step-{s}/{key}.lp")
                check(
                    lp["key"] == key
                    and lp["ids"] == digest(slot["record"]["token_ids"])
                    and lp["adapter"] == slot["record"]["adapter_sha"],
                    "probability evidence",
                )
        check(
            r["rollout_sha"]
            == files["train/online/step-" + s + "/adapter_model.safetensors"][0]
            and r["scoring_sha"] == c["scoring"],
            "wrong rollout or reward version",
        )
        for suffix in ("", "-4k"):
            grade = js(f"graded{suffix}-{s}.json")
            auto = js(f"auto{suffix}-{s}.json")
            check(
                len(auto["slots"]) == 128
                and grade["version"] == "Native-Minimal"
                and grade["rule"]
                == "5fc1165d9c6310f9df4d7855892e8d6787976439b851faa5fc82637341dd3a66",
                "unfrozen reward receipt",
            )
            if not suffix:
                check(
                    r["rewards"] == grade["rewards"]
                    and r["actions"] == grade["actions"],
                    "routing drift",
                )
            for slot, key in zip(auto["slots"], keys, strict=True):
                check(
                    slot["key"] == key
                    and slot["output"] == js(f"online/step-{s}/{key}.json")["sha"],
                    "slot mismatch",
                )
                cache = get(
                    obj(root, files["reward_cache/" + h(slot["visible"]) + ".json"][0])
                )
                check(cache.items() <= slot.items(), "missing or wrong reward object")
            check(
                grade["auto"] == files[f"train/auto{suffix}-{s}.json"][0]
                and grade["request"] == digest(js("score-" + s + ".json")),
                "reward receipt",
            )
        if i["method"].startswith("isdpo"):
            g = "train/gates/" + name(c["attempt"]) + "/"
            check(
                files[g + "gate.json"][0] == c["gate_sha"]
                and r["bikl"]["ema_after"] == c["ema_after"],
                "gate",
            )
            if r["bikl"].get("positions_sha"):
                check(
                    files[g + "positions.npy"][0] == r["bikl"]["positions_sha"],
                    "positions",
                )
    if deep:
        state = tensors(path(c["file"]), i, n, u, c["version"], c, extra)
        if i["scope"] in ("formal", "split"):
            from safetensors.torch import load_file
            import torch

            check(
                qwen_shape(state["adapter"]),
                "wrong Qwen adapter size",
            )
            for rank, shard in enumerate(r["shards"]):
                check(shard["version"] == c["before"], "mixed student versions")
                if rank:
                    check(
                        digest(state["ranks"][rank - 1]["gpu"])
                        == shard["rank_rng_sha"],
                        "mixed rank RNG",
                    )
            synced = load_file(
                str(path(f"online/step-{n+1:03}/adapter_model.safetensors"))
            )
            check(
                set(synced) == set(state["adapter"])
                and all(torch.equal(t, synced[k]) for k, t in state["adapter"].items()),
                "unmatched rollout weights",
            )


def is_tensor(k):
    return bool(
        re.fullmatch(
            r"train/(state-\d{3}\.pt|online/step-\d{3}/adapter_model\.safetensors)", k
        )
    )


def needed(i, k, n):
    # The frozen I-SDPO verifier and final audit read EVERY AdamW/EMA file.
    # Baselines consume only the last transaction and its next rollout copy.
    if not is_tensor(k) or i["method"].startswith("isdpo") or i["total"] == 8:
        return True
    return k in {
        f"train/state-{n:03}.pt",
        f"train/online/step-{n+1:03}/adapter_model.safetensors",
    }


def verify(root, key, expected=None, deep=True, known=None):
    top = loadpoint(root, key)
    target = top["batch"]
    files = {}
    last = None
    step = None
    seen = set()
    size = 0
    for point in chain(root, key):
        m = loadpoint(root, point)
        if expected:
            check(digest(m["identity"]) == expected, "untrusted experiment identity")
        check(not last or m["identity"] == last["identity"], "lineage mismatch")
        for k, (a, b) in m["files"].items():
            if k in files and not k.startswith(("results/", "evaluation/", "log/")):
                check(files[k] == [a, b], "immutable file changed")
            files[k] = [a, b]
            if not needed(m["identity"], k, target):
                continue
            o = obj(root, a)
            check(file(o).stat().st_size == b, "truncated object")
            if a not in seen:
                size += b
                check(size <= LIMIT and len(seen) < 200000, "archive limit")
                if not known or a not in known:
                    check(sha(o) == a, "object corrupt " + a)
                seen.add(a)
        if not last or last["batch"] != m["batch"]:
            check(
                m["batch"] == (last["batch"] + 1 if last else 1), "missing parent batch"
            )
            inspect_step(
                root,
                m,
                files,
                step,
                deep
                and needed(m["identity"], f"train/state-{m['batch']:03}.pt", target)
                and (
                    not known
                    or m["files"].get("train/state-%03d.pt" % m["batch"], [None])[0]
                    not in known
                ),
            )
            step = m
        else:
            check(
                m["updates"] == last["updates"] and m["version"] == last["version"],
                "metadata changed student",
            )
        if m["identity"]["scope"] == "formal" and m["phase"] in (
            "trained",
            "evaluation",
            "archived",
        ):
            done = get(obj(root, files["train/complete.json"][0]))
            model = get(obj(root, files["train/final/model.json"][0]))
            check(
                done["manifest_sha"] == files["train/final/model.json"][0]
                and done["weight_id"] == model["weight_id"],
                "final model identity",
            )
            for k in ("adapter_model.safetensors", "adapter_config.json"):
                check(
                    model["files"][k] == files["train/final/" + k][0],
                    "final adapter file",
                )
            if m["phase"] == "archived":
                check("evaluation/live.sqlite" in files, "missing eval database")
                result = get(obj(root, files["results/final.json"][0]))
                if m["identity"]["method"].startswith("isdpo"):
                    check(
                        result["validation"] == files["results/VALIDATION.json"][0]
                        and result["model"]["weight_id"] == done["weight_id"]
                        and get(obj(root, files["results/auto.done"][0]))["count"]
                        == 2960,
                        "partial I-SDPO archive",
                    )
                else:
                    check(
                        result["weight_id"] == done["weight_id"]
                        and result["report"]["generation_gaps"]
                        == result["report"]["scoring_gaps"]
                        == 0,
                        "partial baseline archive",
                    )
        if m["phase"] == "archived":
            check(
                "results/final.json" in files
                and "train/complete.json" in files
                and not m["inflight"],
                "terminal evidence missing",
            )
        last = m
    check(last is not None, "no verified checkpoint")
    return last, {k: v for k, v in files.items() if needed(top["identity"], k, target)}
