"""Offline exact-base delta. Releases and their Git repositories are never edited."""

from pathlib import Path
import sys, os, shutil, json, hashlib, fcntl, re, tempfile, subprocess

PIN = "a266b7860a5460f3c1982f6572e8ae82cc755957"
BASE_HASH = "4c3bdb2b924faa15eb82e4be7623e7402570985336d98d067560291016e9fe26"
HERE = Path(__file__).resolve().parent


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def safe(p):
    need(
        p.is_absolute() and p.resolve() == p and not p.is_symlink(),
        "indirect path: " + str(p),
    )
    return p


def paths(root):
    safe(root)
    result = {}
    for f in root.rglob("*"):
        need(not f.is_symlink(), "symlink")
        if f.is_dir():
            continue
        need(f.is_file() and f.stat().st_nlink == 1, "non-regular or shared member")
        result[f.relative_to(root).as_posix()] = f
    return result


def parse(root, expected):
    f = safe(root / "SHA256SUMS")
    need(sha(f) == expected, "untrusted manifest")
    out = {}
    for line in f.read_text().splitlines():
        h, k = line.split("  ", 1)
        need(
            re.fullmatch("[0-9a-f]{64}", h)
            and k not in out
            and k != "SHA256SUMS"
            and not Path(k).is_absolute()
            and ".." not in Path(k).parts
            and k == Path(k).as_posix(),
            "unsafe manifest",
        )
        out[k] = h
    return out


def verify(root, h, rev=None):
    expected = parse(root, h)
    actual = paths(root)
    need(set(actual) == set(expected) | {"SHA256SUMS"}, "unexpected/missing local file")
    if rev:
        need((root / "REVISION").read_text() == rev + "\n", "wrong base revision")
        code = root / "code" / rev
        need((code / "kbatctl").stat().st_mode & 0o100, "missing executable")
    for k, v in expected.items():
        need(sha(actual[k]) == v, "corruption " + k)
    if rev:

        def git(*args):
            return (
                subprocess.check_output(
                    ["git", "--no-optional-locks", "-C", code, *args]
                )
                .decode()
                .strip()
            )

        need(
            git("rev-parse", "HEAD") == rev
            and not git("status", "--porcelain", "-uall"),
            "dirty or foreign checkout",
        )
    return expected


def diff(a, b):
    return {
        "add": sorted(b.keys() - a.keys()),
        "replace": sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
        "delete": sorted(a.keys() - b.keys()),
    }


def projection(a, b, changes):
    if PIN in (
        "77da2918d8f699bb1c7d440d43071c462415c3c1",
        "cd10665a67441b28c01cd9b96e73042bb6c8a9e0",
        "a3a4e0eb3aa4687f339b3ad666784dd812eb38ae",
    ):
        need(
            not any(
                k.startswith("stage1/") for items in changes.values() for k in items
            ),
            "changed fixed layer",
        )
        return None
    prefix = "stage1/"
    fixed = {
        prefix + k
        for k in (
            "SHA256SUMS",
            "cpu.sh",
            "FINAL_VAST_DEPLOYMENT_GUIDE.md",
            "STAGE1_CODEX_INSTRUCTIONS.md",
            "kit/base/SHA256SUMS.qwen",
            "kit/base/inputs/stage0a/scripts/SHA256SUMS",
            "kit/base/inputs/stage0a/scripts/gpu_probe.py",
            "kit/base/inputs/stage0a/scripts/preflight.py",
            "kit/base/inputs/stage0a/scripts/verify_environment_gpu.sh",
            "kit/base/scripts/entry.py",
            "kit/platform/kbat-stage0c.tar.gz",
            "portable/cli.py",
            "portable/hardware.py",
            "portable/vendor/gpu_probe.py",
            "portable/vendor/preflight.py",
            "preflight.py",
            "kit/SHA256SUMS",
            "kit/isdpo/fresh.json",
            "kit/isdpo/fresh.tar.zst",
            "kit/platform/PACKAGE.sha256",
            "kit/platform/stage0d.tar.gz",
            "portable/PACKAGE.sha256",
            "portable/isd_assets.py",
            "portable/isd_adapt.py",
        )
    }
    need(
        a[prefix + "SHA256SUMS"]
        == "61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c"
        and b[prefix + "SHA256SUMS"]
        == "b391043dc939d7e5847b537e066c4cde7bf6c21bed2d21d76573a8b46b2a3c3e"
        and {k for items in changes.values() for k in items if k.startswith(prefix)}
        == fixed,
        "fixed layer drift",
    )
    return "stage1/kit/isdpo/fresh.tar.zst"


def choose_base(old):
    global PIN, BASE_HASH
    avx = "a88abfda971986b9ff19e149477e378e410ef222b6a4395e35238c321cb3d3fa"
    if sha(safe(old / "SHA256SUMS")) == avx:
        PIN, BASE_HASH = "77da2918d8f699bb1c7d440d43071c462415c3c1", avx
        return
    if (
        sha(old / "SHA256SUMS")
        == "12336f803352126e3377ff96567443f75893780bf36c34c47729ea68cd0c27ae"
    ):
        PIN = "cd10665a67441b28c01cd9b96e73042bb6c8a9e0"
        BASE_HASH = "12336f803352126e3377ff96567443f75893780bf36c34c47729ea68cd0c27ae"
        return
    if (
        sha(safe(old / "SHA256SUMS"))
        == "bbdb7097d265c7886993306179ceb14a0e061dd38e5797b92a0cc9c2d9a74146"
    ):
        PIN = "a3a4e0eb3aa4687f339b3ad666784dd812eb38ae"
        BASE_HASH = "bbdb7097d265c7886993306179ceb14a0e061dd38e5797b92a0cc9c2d9a74146"


def make(old, new, out):
    choose_base(old)
    verify(old, BASE_HASH, PIN)
    need(not out.exists(), "delta path taken")
    a = parse(old, BASE_HASH)
    h = sha(new / "SHA256SUMS")
    b = parse(new, h)
    rev = (new / "REVISION").read_text().strip()
    need(re.fullmatch("[a-f0-9]{40}", rev) and rev != PIN, "wrong target revision")
    changes = diff(a, b)
    derived = projection(a, b, changes)
    out.mkdir()
    for k in changes["add"] + changes["replace"] + ["SHA256SUMS"]:
        if k == derived:
            continue
        p = out / "payload" / k
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(new / k, p)
    shutil.copy(HERE / "publication.py", out / "publication.py")
    shutil.copy(Path(__file__), out / "update.py")
    (out / "delta.json").write_text(
        json.dumps(
            dict(
                base=PIN,
                base_sha=BASE_HASH,
                revision=rev,
                target_sha=h,
                changes=changes,
                derive_locally=derived,
            ),
            indent=2,
        )
        + "\n"
    )
    for op in ["apply", "rollback"]:
        f = out / (op + ".sh")
        f.write_text(
            '#!/bin/bash\nset -euo pipefail\nexec /usr/bin/python3 -IB "$(dirname "$(realpath "$0")")/update.py" '
            + op
            + ' "$@"\n'
        )
        f.chmod(0o700)
    (out / "SHA256SUMS").write_text(
        "".join(sha(f) + "  " + k + "\n" for k, f in sorted(paths(out).items()))
    )
    print("delta", sha(out / "SHA256SUMS"))


def idle(root):
    need(
        (root / ".stage0d").read_text().strip() == "fresh"
        and (root / ".kbat-stage0b").read_text().strip() == str(root),
        "wrong deployment",
    )
    ticket = root / ".stage1-started"
    if ticket.exists():
        status = safe(Path(json.loads(ticket.read_bytes())["output"]) / "status.json")
        need("ended" in json.loads(status.read_bytes()), "active or unverified smoke")
    locks = []
    for f in [root / "stage0c/control.lock", root / ".s1-validation.lock"]:
        fd = os.open(safe(f), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(fd)
    return locks


def deploy(op, old, store, root, checksum):
    choose_base(old)
    need(op in ("apply", "rollback"), "bad operation")
    verify(HERE, str(checksum))
    meta = json.loads((HERE / "delta.json").read_bytes())
    rev = meta["revision"]
    need(
        re.fullmatch("[a-f0-9]{40}", rev)
        and meta["base"] == PIN
        and meta["base_sha"] == BASE_HASH,
        "wrong delta",
    )
    for p in (old, root, HERE):
        need(not store.is_relative_to(p) and not p.is_relative_to(store), "overlap")
    store.mkdir(exist_ok=True)
    pointer = safe(store / "ACTIVE")
    new = safe(store / rev)
    current = pointer.read_text().strip() if pointer.exists() else str(old)
    need(current == str(old if op == "apply" else new), "local conflict")
    need(
        not new.exists() or op == "rollback" or pointer.exists(),
        "unmanaged destination",
    )
    locks = idle(root)
    a = verify(old, BASE_HASH, PIN)
    b = parse(HERE / "payload", meta["target_sha"])
    changes = diff(a, b)
    derived = projection(a, b, changes)
    need(
        changes == meta["changes"] and meta["derive_locally"] == derived,
        "delta mismatch",
    )
    if not new.exists():
        need(op == "apply", "missing release")
        tmp = Path(tempfile.mkdtemp(dir=store, prefix=".building-"))
        changed = set(changes["add"] + changes["replace"] + ["SHA256SUMS"])
        for k in sorted(set(b) | {"SHA256SUMS"}):
            p = tmp / k
            p.parent.mkdir(exist_ok=True, parents=True)
            if k == derived:
                sys.path.insert(0, str(HERE))
                from publication import project

                project(old / k, p, root / "runtime/env")
                need(sha(p) == b[k], "local publication archive drift")
            else:
                shutil.copy((HERE / "payload" if k in changed else old) / k, p)
        verify(tmp, meta["target_sha"], rev)
        need(not new.exists(), "concurrent publish")
        tmp.rename(new)
    else:
        verify(new, meta["target_sha"], rev)
    selected = new if op == "apply" else old
    with tempfile.NamedTemporaryFile(mode="w", dir=store, delete=False) as f:
        f.write(str(selected) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, pointer)
    print(op, selected)


if __name__ == "__main__":
    os.umask(0o077)
    for k in list(os.environ):
        if k.startswith("GIT_"):
            os.environ.pop(k)
    os.environ.update(
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_OPTIONAL_LOCKS="0"
    )
    try:
        op = sys.argv[1]
        if op == "make":
            make(*[safe(Path(p)) for p in sys.argv[2:]])
        else:
            deploy(op, *[safe(Path(p)) for p in sys.argv[2:5]], sys.argv[5])
    except Exception as e:
        print("BLOCKED", e, file=sys.stderr)
        sys.exit(3)
