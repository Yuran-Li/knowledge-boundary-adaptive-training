import hashlib, json, os, subprocess, tempfile
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    with open(path, "rb") as f:
        for line in f:
            yield json.loads(line)


def js(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else js(x).encode()).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
        f.write(data if isinstance(data, str) else js(data) + "\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        if exclusive:
            os.link(f.name, path)
        else:
            os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def local(root, rel):
    p = root / rel
    check(
        not Path(rel).is_absolute()
        and ".." not in Path(rel).parts
        and p.resolve() == p.absolute(),
        "private path escape or symlink",
    )
    return p


@lru_cache
def commit():
    return subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip()
