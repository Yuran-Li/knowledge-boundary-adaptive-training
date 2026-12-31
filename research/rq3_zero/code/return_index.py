"""Local file integrity for a sealed run/view. No network or transfer operations."""

import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portable import sha, safe, dump, load, checked, require


def files(root):
    rows = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(), "linked entry")
        if p.is_dir():
            continue
        require(p.is_file() and p.resolve() == p, "nonstandard file")
        rel = p.relative_to(root)
        if any(
            n.startswith(".") or n == "tmp" or n.endswith(".pending") for n in rel.parts
        ):
            continue
        require(
            p.suffix.lower()
            in {
                ".json",
                ".jsonl",
                ".pt",
                ".safetensors",
                ".csv",
                ".md",
                ".log",
                ".sha256",
                ".txt",
                ".npz",
            },
            "unapproved file type",
        )
        rows[str(rel)] = [p.stat().st_size, sha(p)]
    return rows


def run(argv):
    require(
        len(argv) in (4, 5),
        "index or verify, root, manifest outside root, optional expected SHA",
    )
    _, cmd, base, path, *pin = argv
    root, manifest = safe(base), safe(path)
    require(
        root.is_dir() and not manifest.is_relative_to(root),
        "external manifest required",
    )
    if cmd == "index":
        require(not pin and not manifest.exists(), "new manifest only")
        content = files(root)
        require(bool(content), "empty view")
        dump(
            manifest,
            dict(
                protocol=sha(Path(__file__).with_name("protocol.json")), files=content
            ),
        )
        print(sha(manifest))
    else:
        require(cmd == "verify" and len(pin) == 1, "expected digest")
        checked(manifest, pin[0])
        doc = load(manifest)
        require(
            doc["protocol"] == sha(Path(__file__).with_name("protocol.json"))
            and files(root) == doc["files"],
            "return mismatch",
        )
        print("local integrity PASS", len(doc["files"]))


if __name__ == "__main__":
    os.umask(0o077)
    run(sys.argv)
