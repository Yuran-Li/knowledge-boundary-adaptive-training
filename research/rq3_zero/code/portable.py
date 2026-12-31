import os, json, tempfile, hashlib, re
from pathlib import Path


class Blocked(RuntimeError):
    pass


def require(ok, why):
    if not ok:
        raise Blocked(why)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    p = Path(p)
    require(
        p.resolve() == p.absolute() and p.is_file(), "missing or linked file " + str(p)
    )
    return json.loads(p.read_bytes())


def uid(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def safe(path):
    p = Path(path).absolute()
    require(
        p == p.resolve()
        and p != Path("/")
        and re.fullmatch(r"/[a-zA-Z0-9._+/-]+", str(p))
        and ".." not in p.parts,
        "unsafe or linked path " + str(p),
    )
    return p


def checked(p, h):
    require(
        p.is_file() and p.resolve() == p and sha(p) == h,
        "digest mismatch or symlink " + str(p),
    )
