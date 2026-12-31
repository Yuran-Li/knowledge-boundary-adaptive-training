"""Export a reviewed commit or assemble a new offline Zero execution directory."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from research import bindings, source
from src.kbat.common import check, digest, sha

PRIVATE = "6f2e0eff23846527ed973a21d2f3d4c588d1ae170ab421cc88abd0d9ea4eeecd"
PREFIX = "research/rq3_zero/code"


def export(commit):
    check(source.inspect(REPO)["commit"] == commit, "expected full, clean HEAD")
    bindings.check_files(REPO)
    tree = source.git(REPO, "ls-tree", "-r", commit, "--", PREFIX).decode()
    files = {}
    for row in tree.splitlines():
        meta, path = row.split("\t")
        mode, kind, blob = meta.split()
        check(mode == "100644" and kind == "blob" and Path(path).parent == Path(PREFIX),
              "unexpected runtime entry")
        files[Path(path).name] = source.git(REPO, "cat-file", "blob", blob)
    lock = files["protocol.json"]
    check(digest(lock) == source.ZERO_PROTOCOL, "unapproved protocol")
    expected = json.loads(lock)["source"] | {"protocol.json": source.ZERO_PROTOCOL}
    check({k: digest(v) for k, v in files.items()} == expected, "runtime drift")
    return files


def archive(path, files):
    # Match the reviewed v2 tar headers and gzip framing.
    with path.open("xb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=4
    ) as gz, tarfile.open(fileobj=gz, mode="w|") as tar:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("code/" + name)
            info.mode, info.size = 0o600, len(data)
            tar.addfile(info, io.BytesIO(data))


def assemble(root, package, files):
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "release"
        (stage / "code").mkdir(parents=True)
        for name, data in files.items():
            (stage / "code" / name).write_bytes(data)
        data = package.read_bytes()
        check(digest(data) == PRIVATE, "unapproved private archive")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar:
                check(member.isfile() and member.name.startswith("data/"), "bad input")
                tar.extract(member, stage, filter="data")
                (stage / member.name).chmod(0o400)
        subprocess.run(
            [sys.executable, "-IB", stage / "code/entry.py", "preflight",
             "--pin", source.ZERO_PROTOCOL], check=True, cwd=stage,
        )
        check(not root.exists() and not root.is_symlink(), "occupied destination")
        stage.rename(root)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--root", type=Path)
    dest.add_argument("--archive", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    path = args.root or args.archive
    check(path.is_absolute() and path.resolve() == path and path.parent.is_dir()
          and not path.exists() and not path.is_symlink(), "need a fresh absolute path")
    # A sandbox may mount empty .git placeholders above the private artifact
    # area. Reject actual checkouts, linked worktrees and Git metadata paths.
    for parent in path.parents:
        marker = parent / ".git"
        check(parent != REPO and parent.name != ".git" and not marker.is_file()
              and not marker.is_symlink() and not (marker / "HEAD").exists(),
              "outside Git only")
    check(bool(args.root) == bool(args.data), "use --data only with --root")
    files = export(args.commit)
    if args.archive:
        archive(path, files)
        print("source SHA-256", sha(path))
    else:
        assemble(path, args.data, files)
    print("commit", args.commit, "protocol", source.ZERO_PROTOCOL, "files", len(files))


if __name__ == "__main__":
    main()
